"""
Query Refinement Module

Refines PubMed queries based on user feedback (thumbs up/down on retrieved articles).
Analyzes positive and negative feedback to generate improved queries.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from collections import Counter
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)


class QueryRefiner:
    """
    Refines queries based on user feedback on retrieved articles.
    
    Uses TF-IDF analysis to identify important terms from liked articles
    and exclusion terms from disliked articles.
    """
    
    MIN_FEEDBACK_ITEMS = 1  # Minimum items needed for refinement
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=50,
            stop_words='english',
            ngram_range=(1, 2),
            min_df=1,
            lowercase=True
        )
    
    def refine_query(self, 
                    original_query: str,
                    positive_articles: List[Dict[str, Any]],
                    negative_articles: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Refine query based on user feedback.
        
        Args:
            original_query: The original PubMed search query
            positive_articles: Articles user liked (thumbs up)
            negative_articles: Articles user disliked (thumbs down)
            
        Returns:
            Dictionary containing refined query and explanation
            
        Raises:
            ValueError: If insufficient feedback provided
        """
        if not positive_articles and not negative_articles:
            raise ValueError("No feedback provided. At least one article must be rated.")
        
        if len(positive_articles) < self.MIN_FEEDBACK_ITEMS:
            raise ValueError(f"At least {self.MIN_FEEDBACK_ITEMS} positive rating(s) required for query refinement.")
        
        # Extract refinement terms from positive articles
        refinement_terms = self._extract_refinement_terms(positive_articles)
        
        # Extract exclusion terms from negative articles (if any)
        exclusion_terms = []
        if negative_articles:
            exclusion_terms = self._generate_exclusion_terms(positive_articles, negative_articles)
        
        # Generate refined query
        refined_query, explanation = self._generate_refined_query(
            original_query,
            refinement_terms,
            exclusion_terms,
            len(positive_articles),
            len(negative_articles)
        )
        
        # Calculate confidence based on feedback quality
        confidence = self._calculate_confidence(
            len(positive_articles),
            len(negative_articles),
            refinement_terms,
            exclusion_terms
        )
        
        return {
            'refined_query': refined_query,
            'original_query': original_query,
            'explanation': explanation,
            'confidence': confidence,
            'refinement_terms': refinement_terms,
            'exclusion_terms': exclusion_terms,
            'feedback_stats': {
                'positive_count': len(positive_articles),
                'negative_count': len(negative_articles)
            }
        }
    
    def _extract_refinement_terms(self, positive_articles: List[Dict[str, Any]]) -> List[str]:
        """
        Extract important terms from positively rated articles.
        
        Args:
            positive_articles: List of articles user liked
            
        Returns:
            List of important terms to add to query
        """
        if not positive_articles:
            return []
        
        # Combine titles and abstracts
        texts = []
        for article in positive_articles:
            text_parts = []
            
            # Title is most important (weight it by including multiple times)
            if article.get('title'):
                text_parts.extend([article['title']] * 3)
            
            # Abstract
            if article.get('abstract'):
                text_parts.append(article['abstract'][:500])  # First 500 chars
            
            # MeSH terms are highly relevant
            if article.get('mesh_terms'):
                text_parts.append(' '.join(article['mesh_terms']))
            
            if text_parts:
                texts.append(' '.join(text_parts))
        
        if not texts:
            return []
        
        try:
            # Apply TF-IDF
            tfidf_matrix = self.vectorizer.fit_transform(texts)
            feature_names = self.vectorizer.get_feature_names_out()
            
            # Calculate average TF-IDF scores
            avg_scores = np.mean(tfidf_matrix.toarray(), axis=0)
            
            # Get top terms
            top_indices = avg_scores.argsort()[-8:][::-1]  # Top 8 terms
            top_terms = [feature_names[i] for i in top_indices if avg_scores[i] > 0.1]
            
            logger.info(f"Extracted {len(top_terms)} refinement terms from {len(positive_articles)} positive articles")
            return top_terms[:5]  # Return top 5
            
        except Exception as e:
            logger.error(f"Error extracting refinement terms: {e}")
            return []
    
    def _generate_exclusion_terms(self, 
                                  positive_articles: List[Dict[str, Any]],
                                  negative_articles: List[Dict[str, Any]]) -> List[str]:
        """
        Identify terms that appear in negative articles but not in positive ones.
        
        Args:
            positive_articles: Articles user liked
            negative_articles: Articles user disliked
            
        Returns:
            List of terms to exclude from search
        """
        if not negative_articles:
            return []
        
        # Extract terms from negative articles
        negative_texts = []
        for article in negative_articles:
            text_parts = []
            if article.get('title'):
                text_parts.append(article['title'])
            if article.get('abstract'):
                text_parts.append(article['abstract'][:300])
            if text_parts:
                negative_texts.append(' '.join(text_parts))
        
        if not negative_texts:
            return []
        
        try:
            # Apply TF-IDF on negative articles
            neg_vectorizer = TfidfVectorizer(
                max_features=30,
                stop_words='english',
                ngram_range=(1, 2),
                lowercase=True
            )
            neg_tfidf = neg_vectorizer.fit_transform(negative_texts)
            neg_features = neg_vectorizer.get_feature_names_out()
            neg_scores = np.mean(neg_tfidf.toarray(), axis=0)
            
            # Get terms unique to negative articles
            positive_terms = set(self._extract_all_terms(positive_articles))
            exclusion_candidates = []
            
            for idx, score in enumerate(neg_scores):
                term = neg_features[idx]
                if term not in positive_terms and score > 0.15:
                    exclusion_candidates.append(term)
            
            logger.info(f"Identified {len(exclusion_candidates)} potential exclusion terms")
            return exclusion_candidates[:3]  # Return top 3 exclusion terms
            
        except Exception as e:
            logger.error(f"Error generating exclusion terms: {e}")
            return []
    
    def _extract_all_terms(self, articles: List[Dict[str, Any]]) -> List[str]:
        """Helper to extract all terms from articles"""
        terms = []
        for article in articles:
            if article.get('title'):
                terms.extend(article['title'].lower().split())
            if article.get('mesh_terms'):
                terms.extend([t.lower() for t in article['mesh_terms']])
        return terms
    
    def _generate_refined_query(self,
                               original_query: str,
                               refinement_terms: List[str],
                               exclusion_terms: List[str],
                               positive_count: int,
                               negative_count: int) -> Tuple[str, str]:
        """
        Generate the refined query and explanation.
        
        Args:
            original_query: Original query string
            refinement_terms: Terms to add
            exclusion_terms: Terms to exclude
            positive_count: Number of positive ratings
            negative_count: Number of negative ratings
            
        Returns:
            Tuple of (refined_query, explanation)
        """
        # Parse original query to identify components
        original_clean = original_query.strip()
        
        # Build refined query
        query_parts = []
        explanation_parts = []
        
        # Add original query as base
        if original_clean:
            query_parts.append(f"({original_clean})")
            explanation_parts.append(f"Kept your original query as the base")
        
        # Add refinement terms
        if refinement_terms:
            refinement_query = " OR ".join(refinement_terms)
            query_parts.append(f"({refinement_query})")
            explanation_parts.append(
                f"Added {len(refinement_terms)} key terms from articles you liked: {', '.join(refinement_terms[:3])}"
                + (f", and {len(refinement_terms) - 3} more" if len(refinement_terms) > 3 else "")
            )
        
        # Combine with AND logic
        if len(query_parts) > 1:
            refined_query = " AND ".join(query_parts)
        else:
            refined_query = query_parts[0] if query_parts else original_clean
        
        # Add exclusion terms using NOT
        if exclusion_terms:
            exclusion_query = " OR ".join(exclusion_terms)
            refined_query = f"({refined_query}) NOT ({exclusion_query})"
            explanation_parts.append(
                f"Excluded {len(exclusion_terms)} terms from articles you disliked: {', '.join(exclusion_terms)}"
            )
        
        # Build explanation
        explanation = ". ".join(explanation_parts)
        explanation += f". Based on {positive_count} positive rating(s)"
        if negative_count > 0:
            explanation += f" and {negative_count} negative rating(s)"
        explanation += "."
        
        return refined_query, explanation
    
    def _calculate_confidence(self,
                             positive_count: int,
                             negative_count: int,
                             refinement_terms: List[str],
                             exclusion_terms: List[str]) -> float:
        """
        Calculate confidence score for the refined query.
        
        Higher confidence with:
        - More feedback items
        - More refinement terms found
        - Balanced positive/negative feedback
        
        Args:
            positive_count: Number of positive ratings
            negative_count: Number of negative ratings
            refinement_terms: Extracted refinement terms
            exclusion_terms: Extracted exclusion terms
            
        Returns:
            Confidence score between 0 and 1
        """
        # Base confidence from feedback volume
        total_feedback = positive_count + negative_count
        volume_score = min(total_feedback / 10.0, 1.0)  # Cap at 10 items
        
        # Term extraction quality
        term_score = min(len(refinement_terms) / 5.0, 1.0)  # Cap at 5 terms
        
        # Balance score (prefer having both positive and negative)
        if positive_count > 0 and negative_count > 0:
            balance_score = 1.0
        else:
            balance_score = 0.7
        
        # Weighted average
        confidence = (0.4 * volume_score + 0.4 * term_score + 0.2 * balance_score)
        
        return round(confidence, 2)


def refine_query_from_feedback(original_query: str,
                               positive_pmids: List[str],
                               negative_pmids: List[str],
                               all_articles: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Main entry point for query refinement.
    
    Args:
        original_query: Original search query
        positive_pmids: List of PMIDs user liked
        negative_pmids: List of PMIDs user disliked  
        all_articles: All retrieved articles with full data
        
    Returns:
        Dictionary with refined query and metadata
    """
    # Separate articles by feedback
    positive_articles = [a for a in all_articles if a.get('pmid') in positive_pmids]
    negative_articles = [a for a in all_articles if a.get('pmid') in negative_pmids]
    
    if not positive_articles and not negative_articles:
        return {
            'success': False,
            'error': 'No matching articles found for provided PMIDs'
        }
    
    try:
        refiner = QueryRefiner()
        result = refiner.refine_query(original_query, positive_articles, negative_articles)
        return {
            'success': True,
            **result
        }
    except ValueError as e:
        return {
            'success': False,
            'error': str(e)
        }
    except Exception as e:
        logger.error(f"Query refinement failed: {e}", exc_info=True)
        return {
            'success': False,
            'error': f'Refinement error: {str(e)}'
        }

