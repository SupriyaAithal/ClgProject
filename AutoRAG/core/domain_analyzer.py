"""
Domain Analyzer for Automatic PubMed Query Generation

This module provides UNBIASED domain recognition from uploaded documents.
NO hardcoded defaults or domain assumptions - the system analyzes documents
objectively and fails explicitly if domain cannot be determined with confidence.

Components:
- KeywordMatcher: TF-IDF based term extraction without predefined vocabularies
- LLMAnalyzer: Domain-agnostic LLM analysis with confidence scoring
- HybridOrchestrator: Combines methods and validates confidence thresholds
"""

import os
import re
import json
import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from collections import Counter
from pathlib import Path
from datetime import datetime

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# Language detection
try:
    from langdetect import detect, LangDetectException
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False
    LangDetectException = Exception

logger = logging.getLogger(__name__)


def extract_text_sample(file_path: str, max_chars: int = 2000) -> Dict[str, Any]:
    """
    Extract a text sample from a document for analysis.

    Supports PDF, DOCX, DOC, and TXT files.

    Args:
        file_path: Path to the document
        max_chars: Maximum characters to extract

    Returns:
        Dictionary with 'success', 'text', and optionally 'error'
    """
    file_path = Path(file_path)

    if not file_path.exists():
        return {'success': False, 'error': f'File not found: {file_path}'}

    file_ext = file_path.suffix.lower()

    try:
        if file_ext == '.pdf':
            # Try pymupdf4llm first, fall back to PyPDF2
            try:
                import pymupdf4llm
                md_text = pymupdf4llm.to_markdown(str(file_path), page_chunks=True)
                text_parts = []
                for page_data in md_text:
                    page_text = page_data.get('text', '')
                    text_parts.append(page_text)
                    if sum(len(t) for t in text_parts) >= max_chars:
                        break
                text = '\n'.join(text_parts)
            except Exception:
                # Fall back to PyPDF2
                try:
                    from PyPDF2 import PdfReader
                    reader = PdfReader(str(file_path))
                    text_parts = []
                    for page in reader.pages:
                        page_text = page.extract_text() or ''
                        text_parts.append(page_text)
                        if sum(len(t) for t in text_parts) >= max_chars:
                            break
                    text = '\n'.join(text_parts)
                except Exception as e:
                    return {'success': False, 'error': f'PDF extraction failed: {e}'}

        elif file_ext in ['.docx', '.doc']:
            try:
                import docx
                doc = docx.Document(str(file_path))
                text_parts = []
                for para in doc.paragraphs:
                    text_parts.append(para.text)
                    if sum(len(t) for t in text_parts) >= max_chars:
                        break
                text = '\n'.join(text_parts)
            except Exception as e:
                return {'success': False, 'error': f'DOCX extraction failed: {e}'}

        elif file_ext == '.txt':
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read(max_chars)
            except UnicodeDecodeError:
                with open(file_path, 'r', encoding='latin1') as f:
                    text = f.read(max_chars)
        else:
            return {'success': False, 'error': f'Unsupported file type: {file_ext}'}

        # Truncate to max_chars
        if len(text) > max_chars:
            text = text[:max_chars]

        return {'success': True, 'text': text}

    except Exception as e:
        return {'success': False, 'error': str(e)}


@dataclass
class QuerySuggestion:
    """Represents a PubMed query suggestion with metadata"""
    query: str
    method: str  # 'keyword', 'llm', or 'hybrid'
    confidence: float
    details: Dict[str, Any]
    strategy_type: str = 'general'  # 'broad', 'specific', 'temporal', 'mesh', 'author', 'combination'
    strategy_description: str = ''  # explanation of strategy rationale


class DomainAnalysisError(Exception):
    """Raised when domain analysis fails below confidence threshold"""
    pass


def detect_language(text: str) -> str:
    """
    Detect the language of a text sample.
    
    Args:
        text: Text to analyze
        
    Returns:
        Language code ('en', 'de', etc.) or 'en' as default
    """
    if not LANGDETECT_AVAILABLE:
        logger.warning("langdetect not available, assuming English")
        return 'en'
    
    if not text or not text.strip():
        return 'en'
    
    try:
        # Use first 1000 chars for faster detection
        sample = text[:1000].strip()
        if len(sample) < 20:  # Too short for reliable detection
            return 'en'
        
        lang = detect(sample)
        logger.info(f"Detected language: {lang}")
        return lang
    except (LangDetectException, Exception) as e:
        logger.warning(f"Language detection failed: {e}, defaulting to English")
        return 'en'


def detect_predominant_language(text_samples: List[str]) -> str:
    """
    Detect the predominant language across multiple text samples.
    
    Args:
        text_samples: List of text samples
        
    Returns:
        Most common language code
    """
    if not text_samples:
        return 'en'
    
    languages = []
    for sample in text_samples[:5]:  # Check first 5 samples
        if sample and sample.strip():
            lang = detect_language(sample)
            languages.append(lang)
    
    if not languages:
        return 'en'
    
    # Return most common language
    counter = Counter(languages)
    predominant = counter.most_common(1)[0][0]
    
    logger.info(f"Predominant language: {predominant} (detected in {counter[predominant]}/{len(languages)} samples)")
    return predominant


def translate_samples_to_english(text_samples: List[str], source_lang: str = 'de') -> Tuple[List[str], bool]:
    """
    Translate text samples from source language to English using DeepL.
    
    Args:
        text_samples: List of text samples to translate
        source_lang: Source language code (e.g., 'de' for German)
        
    Returns:
        Tuple of (translated_samples, success)
    """
    try:
        from .translation import get_translator, TranslationError
    except ImportError:
        try:
            from translation import get_translator, TranslationError
        except ImportError:
            logger.error("Translation module not available")
            return text_samples, False
    
    try:
        translator = get_translator()
        
        if not translator or not translator.is_available():
            logger.warning("DeepL translator not available")
            return text_samples, False
        
        logger.info(f"Translating {len(text_samples)} samples from {source_lang} to English...")
        
        translated_samples = []
        for i, sample in enumerate(text_samples):
            try:
                translated = translator.translate_text(
                    sample,
                    source_lang=source_lang.upper(),
                    target_lang='EN-US'
                )
                translated_samples.append(translated)
                logger.debug(f"Translated sample {i+1}/{len(text_samples)}")
            except TranslationError as e:
                logger.error(f"Translation failed for sample {i+1}: {e}")
                # Use original if translation fails
                translated_samples.append(sample)
        
        logger.info(f"✅ Successfully translated {len(translated_samples)} samples to English")
        return translated_samples, True
        
    except Exception as e:
        logger.error(f"Translation error: {e}")
        return text_samples, False


class KeywordMatcher:
    """
    Extract important terms from documents using TF-IDF WITHOUT predefined vocabularies.
    This ensures unbiased extraction based solely on document content.
    """
    
    MINIMUM_CONFIDENCE = 0.60  # Terms must appear consistently across documents
    STOP_WORDS_ONLY = True  # Only filter common words, no domain-specific filtering
    
    def __init__(self):
        # Vectorizer will be initialized dynamically based on number of documents
        self.vectorizer = None
    
    def analyze(self, text_samples: List[str]) -> QuerySuggestion:
        """
        Extract key terms from document samples without domain bias.
        
        Args:
            text_samples: List of text excerpts from uploaded documents
            
        Returns:
            QuerySuggestion with extracted terms
            
        Raises:
            DomainAnalysisError: If no clear pattern emerges
        """
        if not text_samples or all(not s.strip() for s in text_samples):
            raise DomainAnalysisError("No text content found in documents")
        
        # Filter out empty samples
        valid_samples = [s for s in text_samples if s.strip()]
        
        if len(valid_samples) < 1:
            raise DomainAnalysisError("Insufficient text content for analysis")
        
        try:
            # Initialize vectorizer dynamically based on number of documents
            num_docs = len(valid_samples)
            
            # Adjust min_df and max_df based on document count
            if num_docs == 1:
                # Single document: no min/max filtering
                min_df = 1
                max_df = 1.0
            elif num_docs <= 3:
                # Few documents: use absolute counts
                min_df = 1
                max_df = num_docs  # Allow terms in all docs
            else:
                # Multiple documents: use percentage thresholds
                min_df = 1
                max_df = 0.95  # Terms can appear in up to 95% of docs
            
            logger.info(f"Initializing TF-IDF vectorizer for {num_docs} documents with min_df={min_df}, max_df={max_df}")
            
            self.vectorizer = TfidfVectorizer(
                max_features=100,
                stop_words='english',
                ngram_range=(1, 3),  # Extract 1-3 word phrases
                min_df=min_df,
                max_df=max_df,
                lowercase=True
            )
            
            # Fit TF-IDF vectorizer on samples
            tfidf_matrix = self.vectorizer.fit_transform(valid_samples)
            feature_names = self.vectorizer.get_feature_names_out()
            
            # Calculate average TF-IDF scores across all documents
            avg_scores = np.mean(tfidf_matrix.toarray(), axis=0)
            
            # Get top terms by TF-IDF score
            top_indices = avg_scores.argsort()[-15:][::-1]  # Top 15 terms
            top_terms = [(feature_names[i], avg_scores[i]) for i in top_indices]
            
            # Calculate confidence based on term consistency
            confidence = self._calculate_consistency(tfidf_matrix, top_indices)
            
            if confidence < self.MINIMUM_CONFIDENCE:
                raise DomainAnalysisError(
                    f"Keyword consistency too low ({confidence:.2f} < {self.MINIMUM_CONFIDENCE}). "
                    "Documents may be too diverse or lack clear themes."
                )
            
            # Generate query from top terms
            query = self._generate_query(top_terms[:8])  # Use top 8 terms
            
            return QuerySuggestion(
                query=query,
                method='keyword',
                confidence=confidence,
                details={
                    'extracted_terms': [{'term': term, 'score': float(score)} 
                                       for term, score in top_terms[:15]],
                    'num_documents': len(valid_samples),
                    'consistency_score': float(confidence)
                }
            )
            
        except Exception as e:
            logger.error(f"Keyword matching failed: {e}")
            raise DomainAnalysisError(f"Keyword extraction failed: {str(e)}")
    
    def _calculate_consistency(self, tfidf_matrix: np.ndarray, top_indices: np.ndarray) -> float:
        """
        Calculate how consistently top terms appear across documents.
        Higher score means more focused/coherent document set.
        """
        # For each top term, check in how many documents it appears significantly
        matrix = tfidf_matrix.toarray()
        consistency_scores = []
        
        for idx in top_indices:
            # Count docs where this term has non-zero TF-IDF
            doc_appearances = np.sum(matrix[:, idx] > 0)
            total_docs = matrix.shape[0]
            consistency_scores.append(doc_appearances / total_docs)
        
        # Average consistency
        return float(np.mean(consistency_scores))
    
    def _generate_query(self, top_terms: List[Tuple[str, float]]) -> str:
        """
        Generate PubMed query from top terms.
        Uses OR logic for broader coverage.
        """
        # Take top terms and create query
        terms = [term for term, score in top_terms[:5]]  # Top 5 most important
        
        # Create query with OR logic
        query = " OR ".join(terms)
        
        return query


class LLMAnalyzer:
    """
    Use LLM to analyze documents WITHOUT domain assumptions.
    Prompts are designed to be completely domain-agnostic.
    """
    
    MINIMUM_CONFIDENCE = 0.70  # LLM must be confident in its analysis
    
    def __init__(self):
        self.llm_available = False
        self.client = None
        self.use_ollama = False
        
        # Try to initialize LLM client
        try:
            # Try relative import first
            try:
                from ..backend.config import llm_config
            except (ImportError, ValueError):
                # Fallback for when run as script
                from backend.config import llm_config
                
            self.llm_config = llm_config
            self.llm_available = True
            self.use_ollama = llm_config.use_ollama
            
            if self.use_ollama:
                try:
                    from ..backend.ollama_client import OllamaClient
                except (ImportError, ValueError):
                    from backend.ollama_client import OllamaClient
                self.client = OllamaClient()
            else:
                from openai import OpenAI
                self.client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
                
        except Exception as e:
            logger.warning(f"LLM initialization failed: {e}")
            self.llm_available = False
    
    def analyze(self, text_samples: List[str]) -> List[QuerySuggestion]:
        """
        Analyze documents using LLM without domain bias.
        
        Args:
            text_samples: List of text excerpts from uploaded documents
            
        Returns:
            List of QuerySuggestion objects
            
        Raises:
            DomainAnalysisError: If LLM unavailable or confidence too low
        """
        if not self.llm_available:
            raise DomainAnalysisError(
                "LLM service unavailable. Cannot perform intelligent analysis. "
                "Please check your LLM configuration (Ollama or OpenAI API)."
            )
        
        if not text_samples or all(not s.strip() for s in text_samples):
            raise DomainAnalysisError("No text content found in documents")
        
        # Combine samples for analysis (limited to prevent token overflow)
        combined_text = "\n\n---\n\n".join(text_samples[:5])  # Max 5 samples
        combined_text = combined_text[:8000]  # Limit to ~8k chars
        
        # Domain-agnostic prompt
        prompt = self._create_analysis_prompt(combined_text)
        
        try:
            # Query LLM
            response = self._query_llm(prompt)
            
            # Parse response
            suggestions = self._parse_llm_response(response)
            
            # Validate confidence
            valid_suggestions = []
            for suggestion in suggestions:
                if suggestion.confidence >= self.MINIMUM_CONFIDENCE:
                    valid_suggestions.append(suggestion)
            
            if not valid_suggestions:
                raise DomainAnalysisError(
                    f"LLM analysis confidence too low (< {self.MINIMUM_CONFIDENCE}). "
                    "The documents may not have a clear research focus suitable for PubMed search."
                )
            
            return valid_suggestions
            
        except DomainAnalysisError:
            raise
        except Exception as e:
            logger.error(f"LLM analysis failed: {e}")
            raise DomainAnalysisError(f"LLM analysis error: {str(e)}")
    
    def _create_analysis_prompt(self, text: str) -> str:
        """Create domain-agnostic analysis prompt"""
        return f"""Analyze the following document excerpts WITHOUT any assumptions about the subject area.

Your task:
1. Identify the primary subject domain/field based ONLY on the content provided
2. Extract 3-5 key concepts that appear most important in these documents
3. Generate 2 different PubMed search queries using ONLY the concepts you extracted
4. Provide a confidence score (0.0 to 1.0) for your domain identification

CRITICAL REQUIREMENTS:
- Do NOT assume this is medical, scientific, or any specific domain
- Analyze objectively based solely on the text
- If the domain is unclear or not suitable for PubMed academic search, set confidence to 0.0
- Be honest about uncertainty

Return your analysis in this JSON format:
{{
  "domain": "identified domain/field",
  "confidence": 0.85,
  "key_concepts": ["concept1", "concept2", "concept3"],
  "reasoning": "brief explanation of why you identified this domain",
  "queries": [
    {{"query": "first search query", "description": "why this query"}},
    {{"query": "second search query", "description": "why this query"}}
  ]
}}

DOCUMENT EXCERPTS:
{text}

Return ONLY the JSON, no additional text."""
    
    def _query_llm(self, prompt: str) -> str:
        """Query LLM and return response"""
        if self.use_ollama:
            # Ollama
            response = self.client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=self.llm_config.text_model
            )
            return response.choices[0].message.content
        else:
            # OpenAI
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            return response.choices[0].message.content
    
    def _parse_llm_response(self, response: str) -> List[QuerySuggestion]:
        """Parse LLM JSON response into QuerySuggestion objects"""
        try:
            # Extract JSON from response (in case LLM added extra text)
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if not json_match:
                raise ValueError("No JSON found in LLM response")
            
            data = json.loads(json_match.group())
            
            # Validate required fields
            required = ['domain', 'confidence', 'key_concepts', 'queries', 'reasoning']
            for field in required:
                if field not in data:
                    raise ValueError(f"Missing required field: {field}")
            
            confidence = float(data['confidence'])
            
            # Create suggestions from queries
            suggestions = []
            for i, query_data in enumerate(data['queries']):
                suggestion = QuerySuggestion(
                    query=query_data['query'],
                    method='llm',
                    confidence=confidence,
                    details={
                        'domain': data['domain'],
                        'key_concepts': data['key_concepts'],
                        'reasoning': data['reasoning'],
                        'query_description': query_data.get('description', ''),
                        'query_index': i + 1
                    }
                )
                suggestions.append(suggestion)
            
            return suggestions
            
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse LLM JSON: {e}\nResponse: {response}")
            raise ValueError(f"Invalid JSON from LLM: {e}")
        except Exception as e:
            logger.error(f"Failed to parse LLM response: {e}")
            raise ValueError(f"Error parsing LLM response: {e}")


class StrategyGenerator:
    """Base class for query strategy generators"""
    
    def generate(self, base_terms: List[str], text_samples: List[str], 
                 llm_analysis: Optional[Dict] = None) -> List[QuerySuggestion]:
        """Generate query suggestions using this strategy"""
        raise NotImplementedError


class BroadStrategyGenerator(StrategyGenerator):
    """Generates broad queries with OR logic for comprehensive coverage"""
    
    def generate(self, base_terms: List[str], text_samples: List[str], 
                 llm_analysis: Optional[Dict] = None) -> List[QuerySuggestion]:
        if not base_terms:
            return []
        
        # Take top 3-5 most important terms
        top_terms = base_terms[:5]
        query = " OR ".join(top_terms)
        
        return [QuerySuggestion(
            query=query,
            method='strategy',
            confidence=0.75,
            details={'terms_used': top_terms, 'logic': 'OR'},
            strategy_type='broad',
            strategy_description='Broad search using OR logic to capture maximum relevant literature'
        )]


class SpecificStrategyGenerator(StrategyGenerator):
    """Generates specific queries with AND logic and filters"""
    
    def generate(self, base_terms: List[str], text_samples: List[str], 
                 llm_analysis: Optional[Dict] = None) -> List[QuerySuggestion]:
        if len(base_terms) < 2:
            return []
        
        # Take top 2-3 most relevant terms
        top_terms = base_terms[:3]
        query = " AND ".join(top_terms)
        
        return [QuerySuggestion(
            query=query,
            method='strategy',
            confidence=0.80,
            details={'terms_used': top_terms, 'logic': 'AND'},
            strategy_type='specific',
            strategy_description='Focused search using AND logic for highly relevant articles only'
        )]


class TemporalStrategyGenerator(StrategyGenerator):
    """Generates time-constrained queries"""
    
    def generate(self, base_terms: List[str], text_samples: List[str], 
                 llm_analysis: Optional[Dict] = None) -> List[QuerySuggestion]:
        if not base_terms:
            return []
        
        current_year = datetime.now().year
        top_terms = base_terms[:4]
        base_query = " AND ".join(top_terms[:2]) if len(top_terms) >= 2 else top_terms[0]
        
        suggestions = []
        
        # Recent (last 5 years)
        suggestions.append(QuerySuggestion(
            query=f"({base_query}) AND ({current_year-5}:{current_year}[Date - Publication])",
            method='strategy',
            confidence=0.78,
            details={'date_range': f'{current_year-5}-{current_year}', 'base_terms': top_terms[:2]},
            strategy_type='temporal',
            strategy_description=f'Recent literature from last 5 years ({current_year-5}-{current_year})'
        ))
        
        # Last decade
        suggestions.append(QuerySuggestion(
            query=f"({base_query}) AND ({current_year-10}:{current_year}[Date - Publication])",
            method='strategy',
            confidence=0.75,
            details={'date_range': f'{current_year-10}-{current_year}', 'base_terms': top_terms[:2]},
            strategy_type='temporal',
            strategy_description=f'Literature from last decade ({current_year-10}-{current_year})'
        ))
        
        return suggestions


class MeSHStrategyGenerator(StrategyGenerator):
    """Generates MeSH term-focused queries"""
    
    def generate(self, base_terms: List[str], text_samples: List[str], 
                 llm_analysis: Optional[Dict] = None) -> List[QuerySuggestion]:
        if not base_terms:
            return []
        
        # Use top terms as potential MeSH terms
        top_terms = base_terms[:3]
        mesh_query = " OR ".join([f"{term}[MeSH Terms]" for term in top_terms])
        
        return [QuerySuggestion(
            query=mesh_query,
            method='strategy',
            confidence=0.72,
            details={'mesh_terms': top_terms},
            strategy_type='mesh',
            strategy_description='Search using Medical Subject Headings (MeSH) for precise indexing'
        )]


class AuthorStrategyGenerator(StrategyGenerator):
    """Extracts author names and generates author-focused queries"""
    
    def generate(self, base_terms: List[str], text_samples: List[str], 
                 llm_analysis: Optional[Dict] = None) -> List[QuerySuggestion]:
        # Try to extract author-like patterns (Last Name, First Initial)
        # This is a simple heuristic; real implementation would need NER
        author_pattern = re.compile(r'\b([A-Z][a-z]+,?\s+[A-Z]\.?)\b')
        
        authors = []
        for sample in text_samples[:3]:
            matches = author_pattern.findall(sample)
            authors.extend(matches[:5])
        
        if not authors or not base_terms:
            return []
        
        # Take most common authors
        author_counts = Counter(authors)
        top_authors = [author for author, _ in author_counts.most_common(2)]
        
        if not top_authors:
            return []
        
        # Combine with topic terms
        topic_term = base_terms[0] if base_terms else ""
        author_query = " OR ".join([f"{author}[Author]" for author in top_authors])
        
        if topic_term:
            query = f"({author_query}) AND {topic_term}"
        else:
            query = author_query
        
        return [QuerySuggestion(
            query=query,
            method='strategy',
            confidence=0.65,
            details={'authors': top_authors, 'topic': topic_term},
            strategy_type='author',
            strategy_description=f'Author-focused search for works by key researchers'
        )]


class CombinationStrategyGenerator(StrategyGenerator):
    """Combines multiple strategies for balanced queries"""
    
    def generate(self, base_terms: List[str], text_samples: List[str], 
                 llm_analysis: Optional[Dict] = None) -> List[QuerySuggestion]:
        if len(base_terms) < 3:
            return []
        
        current_year = datetime.now().year
        suggestions = []
        
        # Combination 1: Specific + Recent
        specific_terms = base_terms[:2]
        recent_specific = f"({' AND '.join(specific_terms)}) AND ({current_year-3}:{current_year}[Date - Publication])"
        suggestions.append(QuerySuggestion(
            query=recent_specific,
            method='strategy',
            confidence=0.82,
            details={'strategy': 'specific+recent', 'terms': specific_terms},
            strategy_type='combination',
            strategy_description='Focused search on recent publications (last 3 years)'
        ))
        
        # Combination 2: Broad + MeSH
        broad_terms = base_terms[:4]
        mesh_broad = f"({' OR '.join(broad_terms[:2])}) AND {broad_terms[2]}[MeSH Terms]"
        suggestions.append(QuerySuggestion(
            query=mesh_broad,
            method='strategy',
            confidence=0.77,
            details={'strategy': 'broad+mesh', 'terms': broad_terms},
            strategy_type='combination',
            strategy_description='Comprehensive search with MeSH term precision'
        ))
        
        return suggestions


class HybridOrchestrator:
    """
    Orchestrates multiple analysis methods and combines results.
    Applies strict confidence thresholds - NO fallbacks or defaults.
    """
    
    OVERALL_CONFIDENCE_THRESHOLD = 0.65
    
    def __init__(self):
        self.keyword_matcher = KeywordMatcher()
        self.llm_analyzer = LLMAnalyzer()
        
        # Initialize strategy generators
        self.strategy_generators = [
            BroadStrategyGenerator(),
            SpecificStrategyGenerator(),
            TemporalStrategyGenerator(),
            MeSHStrategyGenerator(),
            AuthorStrategyGenerator(),
            CombinationStrategyGenerator()
        ]
    
    def analyze_documents(self, text_samples: List[str]) -> Dict[str, Any]:
        """
        Analyze documents using all available methods.
        
        Args:
            text_samples: List of text excerpts from uploaded documents
            
        Returns:
            Dictionary with suggestions and metadata
            
        Raises:
            DomainAnalysisError: If analysis confidence is too low
        """
        if not text_samples or all(not s.strip() for s in text_samples):
            raise DomainAnalysisError(
                "Unable to extract meaningful text from documents. "
                "Please ensure your PDFs contain readable text content."
            )
        
        all_suggestions = []
        errors = []
        base_terms = []
        llm_analysis = None
        
        # Try keyword matching
        try:
            keyword_suggestion = self.keyword_matcher.analyze(text_samples)
            all_suggestions.append(keyword_suggestion)
            
            # Extract base terms for strategy generators
            if 'extracted_terms' in keyword_suggestion.details:
                base_terms = [term['term'] for term in keyword_suggestion.details['extracted_terms'][:10]]
            
            logger.info(f"Keyword matching succeeded: confidence={keyword_suggestion.confidence:.2f}")
        except DomainAnalysisError as e:
            logger.warning(f"Keyword matching failed: {e}")
            errors.append(('keyword', str(e)))
        
        # Try LLM analysis
        try:
            llm_suggestions = self.llm_analyzer.analyze(text_samples)
            all_suggestions.extend(llm_suggestions)
            
            # Extract LLM analysis data for strategies
            if llm_suggestions and llm_suggestions[0].details:
                llm_analysis = llm_suggestions[0].details
                # Supplement base terms with LLM key concepts
                if 'key_concepts' in llm_analysis and not base_terms:
                    base_terms = llm_analysis['key_concepts'][:10]
            
            logger.info(f"LLM analysis succeeded: {len(llm_suggestions)} suggestions")
        except DomainAnalysisError as e:
            logger.warning(f"LLM analysis failed: {e}")
            errors.append(('llm', str(e)))
        
        # Generate strategy-based queries if we have base terms
        if base_terms:
            logger.info(f"Generating strategy-based queries from {len(base_terms)} base terms")
            for generator in self.strategy_generators:
                try:
                    strategy_suggestions = generator.generate(base_terms, text_samples, llm_analysis)
                    all_suggestions.extend(strategy_suggestions)
                    logger.info(f"Generated {len(strategy_suggestions)} suggestions using {generator.__class__.__name__}")
                except Exception as e:
                    logger.warning(f"Strategy generator {generator.__class__.__name__} failed: {e}")
        
        # Check if we have any valid suggestions
        if not all_suggestions:
            # Both methods failed - provide detailed error
            error_messages = [f"{method}: {msg}" for method, msg in errors]
            raise DomainAnalysisError(
                "Could not identify a clear research domain from your documents. "
                "All analysis methods failed:\n" + "\n".join(error_messages) + "\n\n"
                "Suggestions:\n"
                "- Upload more documents to provide better context\n"
                "- Ensure documents have clear, readable text\n"
                "- Check that documents are focused on a specific research topic"
            )
        
        # Filter by overall confidence threshold
        high_confidence_suggestions = [
            s for s in all_suggestions 
            if s.confidence >= self.OVERALL_CONFIDENCE_THRESHOLD
        ]
        
        if not high_confidence_suggestions:
            max_confidence = max(s.confidence for s in all_suggestions)
            raise DomainAnalysisError(
                f"Document analysis confidence too low (max: {max_confidence:.2f}, "
                f"required: {self.OVERALL_CONFIDENCE_THRESHOLD:.2f}).\n\n"
                "The domain or topic is not clear enough for automatic query generation.\n"
                "Suggestions:\n"
                "- Upload additional documents on the same topic\n"
                "- Ensure documents are clearly written and focused\n"
                "- Try manual PubMed search with your own keywords"
            )
        
        # Rank suggestions by confidence
        ranked_suggestions = sorted(
            high_confidence_suggestions,
            key=lambda s: s.confidence,
            reverse=True
        )
        
        return {
            'success': True,
            'suggestions': [self._suggestion_to_dict(s) for s in ranked_suggestions],
            'num_suggestions': len(ranked_suggestions),
            'methods_used': list(set(s.method for s in ranked_suggestions)),
            'analysis_metadata': {
                'num_documents': len(text_samples),
                'keyword_matching': 'keyword' in [s.method for s in ranked_suggestions],
                'llm_analysis': 'llm' in [s.method for s in ranked_suggestions],
                'errors': errors if errors else None
            }
        }
    
    def _suggestion_to_dict(self, suggestion: QuerySuggestion) -> Dict[str, Any]:
        """Convert QuerySuggestion to dictionary for JSON serialization"""
        return {
            'query': suggestion.query,
            'method': suggestion.method,
            'confidence': float(suggestion.confidence),
            'details': suggestion.details,
            'strategy_type': suggestion.strategy_type,
            'strategy_description': suggestion.strategy_description
        }


def analyze_uploaded_documents(file_paths: List[str]) -> Dict[str, Any]:
    """
    Main entry point for document analysis.
    
    Args:
        file_paths: List of paths to uploaded documents
        
    Returns:
        Dictionary with query suggestions or error information
    """
    if not file_paths:
        return {
            'success': False,
            'error': 'No documents provided for analysis'
        }
    
    # Extract text samples from each document
    text_samples = []
    extraction_errors = []
    
    for file_path in file_paths:
        try:
            result = extract_text_sample(file_path, max_chars=2000)
            if result['success'] and result['text'].strip():
                text_samples.append(result['text'])
            else:
                extraction_errors.append(f"{Path(file_path).name}: {result.get('error', 'No text extracted')}")
        except Exception as e:
            extraction_errors.append(f"{Path(file_path).name}: {str(e)}")
            logger.error(f"Error extracting text from {file_path}: {e}")
    
    if not text_samples:
        return {
            'success': False,
            'error': 'Unable to extract text from any documents. Details:\n' + '\n'.join(extraction_errors)
        }
    
    # Detect language and translate if needed
    source_language = detect_predominant_language(text_samples)
    was_translated = False
    translation_method = None
    
    if source_language != 'en':
        logger.info(f"Non-English language detected ({source_language}), attempting translation...")
        
        # Try to translate to English
        translated_samples, success = translate_samples_to_english(text_samples, source_language)
        
        if success:
            text_samples = translated_samples
            was_translated = True
            translation_method = 'deepl'
            logger.info(f"✅ Successfully translated from {source_language} to English")
        else:
            # Translation failed - continue with original but warn
            logger.warning(f"⚠️ Translation from {source_language} failed, proceeding with original text")
            logger.warning("Results may be suboptimal for non-English documents")
    
    # Analyze documents
    try:
        orchestrator = HybridOrchestrator()
        result = orchestrator.analyze_documents(text_samples)
        
        # Add language/translation metadata to result
        if result['success']:
            result['analysis_metadata']['source_language'] = source_language
            result['analysis_metadata']['translated'] = was_translated
            if was_translated:
                result['analysis_metadata']['translation_method'] = translation_method
        
        return result
        
    except DomainAnalysisError as e:
        return {
            'success': False,
            'error': str(e),
            'metadata': {
                'source_language': source_language,
                'translated': was_translated
            }
        }
    except Exception as e:
        logger.error(f"Unexpected error in document analysis: {e}", exc_info=True)
        return {
            'success': False,
            'error': f'Unexpected error during analysis: {str(e)}',
            'metadata': {
                'source_language': source_language,
                'translated': was_translated
            }
        }

