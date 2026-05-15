"""
Unified Document Processor for Scientist Interface

This module consolidates document processing functionality from multiple sources:
- PDF/DOCX text extraction with image/table handling
- PubMed document retrieval and integration
- Text preprocessing and normalization
"""

import os
import json
import hashlib
import base64
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass
from pathlib import Path
import logging

import pymupdf4llm
import fitz
import PyPDF2
import docx
import spacy
from unidecode import unidecode
import re
import requests
from datetime import datetime

# Import translation module
try:
    from .translation import get_translator, TranslationError
    TRANSLATION_AVAILABLE = True
except ImportError:
    try:
        from ...infrastructure.parsing.translation import get_translator, TranslationError
        TRANSLATION_AVAILABLE = True
    except ImportError:
        TRANSLATION_AVAILABLE = False
        TranslationError = Exception

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load spaCy model
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    logger.warning("spaCy English model not found. Install with: python -m spacy download en_core_web_sm")
    nlp = None


@dataclass
class Document:
    """Unified document class for all document types"""
    id: str
    filename: str
    content: str
    metadata: Dict[str, Any]
    source: str  # 'upload' or 'pubmed'
    processed_at: str
    page_contents: Optional[List[Dict]] = None  # For page-by-page content
    workflow_id: Optional[str] = None  # Track which workflow processes this document


class UnifiedDocumentProcessor:
    """Handles all document processing operations"""

    def __init__(self, output_dir: str = "./processed_documents", language: str = 'en'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Document language for processing
        self.language = language.lower() if language else 'en'

        # PubMed API configuration
        self.pubmed_base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
        self.pubmed_email = "user@example.com"
        
        # Initialize translator if language is German
        self.translator = None
        if self.language == 'de' and TRANSLATION_AVAILABLE:
            self.translator = get_translator()
            if self.translator.is_available():
                logger.info("✅ Translation enabled for German documents")
            else:
                logger.warning("⚠️ DeepL translator not available - German text will not be translated")

    def process_uploaded_document(self, file_path: str, language: Optional[str] = None, workflow_id: Optional[str] = None) -> Document:
        """
        Process uploaded PDF or DOCX document.

        Args:
            file_path: Path to the document file
            language: Document language ('de' for German, 'en' for English).
                     If provided, overrides the instance language.
            workflow_id: Optional workflow ID to track which workflow processes this document

        Returns:
            Document: Processed document with optional translation

        Raises:
            TranslationError: If translation is required but fails
        """
        # Use provided language or instance language
        if language:
            self.language = language.lower()
            # Reinitialize translator if needed
            if self.language == 'de' and TRANSLATION_AVAILABLE:
                self.translator = get_translator()
        
        file_path = Path(file_path)
        file_ext = file_path.suffix.lower()

        if file_ext == '.pdf':
            return self._process_pdf(file_path, workflow_id=workflow_id)
        elif file_ext in ['.docx', '.doc']:
            return self._process_docx(file_path, workflow_id=workflow_id)
        elif file_ext == '.txt':
            return self._process_text(file_path, workflow_id=workflow_id)
        else:
            raise ValueError(f"Unsupported file type: {file_ext}")

    def _process_pdf(self, file_path: Path, workflow_id: Optional[str] = None) -> Document:
        """Extract text and metadata from PDF"""
        logger.info(f"Processing PDF: {file_path}")

        try:
            # Try pymupdf4llm first for better formatting and table extraction
            md_text = pymupdf4llm.to_markdown(str(file_path), page_chunks=True)

            # Extract text content and page structure
            full_content = []
            page_contents = []

            for page_data in md_text:
                page_text = page_data.get('text', '')
                page_num = page_data.get('metadata', {}).get('page', 0)

                # Ensure proper encoding for German text
                if isinstance(page_text, bytes):
                    try:
                        page_text = page_text.decode('utf-8')
                    except UnicodeDecodeError:
                        page_text = page_text.decode('latin1')  # Fallback for German text

                # Step 1: Preprocess text (matching notebook: unidecode → fix_broken_line → remove_citations)
                from .enhanced_preprocessing import enhanced_preprocessor
                cleaned_page_text = enhanced_preprocessor.preprocess_text(
                    page_text,
                    preserve_german_chars=False
                )
                logger.info(f"Pre-cleaned page {page_num}: {len(page_text)} -> {len(cleaned_page_text)} chars")

                # Step 2: GPT vision extraction in ORIGINAL language (German if doc is German)
                logger.info(f"Processing page {page_num} with GPT extraction in {self.language}...")
                from .gpt_table_extractor import GPTTableExtractor
                
                # Use original document language for GPT extraction
                gpt_extractor = GPTTableExtractor(language=self.language)
                
                # Extract visual elements if GPT is available
                visual_content = ""
                has_tables = len(page_data.get('tables', [])) > 0
                has_images = len(page_data.get('images', [])) > 0
                
                if gpt_extractor.is_available() and (has_tables or has_images):
                    logger.info(f"Extracting tables/images from page {page_num}...")
                    
                    # Extract tables
                    if has_tables:
                        table_desc = gpt_extractor.extract_tables_from_page(
                            str(file_path), page_num, page_data.get('tables', [])
                        )
                        if table_desc:
                            visual_content += f"\n\n{table_desc}"
                    
                    # Extract images
                    if has_images:
                        image_desc = gpt_extractor.extract_images_from_page(
                            str(file_path), page_num, page_data.get('images', [])
                        )
                        if image_desc:
                            visual_content += f"\n\n{image_desc}"
                
                # Step 3: Combine CLEANED text and visual descriptions
                combined_content = cleaned_page_text  # Use pre-cleaned text
                if visual_content:
                    combined_content = f"{cleaned_page_text}{visual_content}"

                # Step 4: Translate combined content if document is German
                was_translated = False
                if self.language == 'de' and self.translator and self.translator.is_available():
                    logger.info(f"Translating page {page_num} from German to English...")
                    try:
                        combined_content = self.translator.translate_text(
                            combined_content, 
                            source_lang='DE', 
                            target_lang='EN-US'
                        )
                        was_translated = True
                        logger.info(f"✅ Page {page_num} translated successfully")
                    except TranslationError as e:
                        logger.error(f"Translation failed for page {page_num}: {e}")
                        raise  # Re-raise to stop workflow
                
                # Step 5: Final result
                # Text was already preprocessed in Step 1 (matching notebook pipeline)
                effective_language = 'en' if was_translated else self.language

                if was_translated:
                    # After translation, re-apply notebook preprocessing to the translated text
                    processed_text = enhanced_preprocessor.preprocess_text(combined_content, preserve_german_chars=False)
                    logger.info(f"Page {page_num} post-translation preprocessing - {len(processed_text)} characters")
                else:
                    # Text already preprocessed in Step 1
                    processed_text = combined_content
                    logger.info(f"Completed page {page_num} processing - {len(processed_text)} characters")

                if processed_text.strip():
                    full_content.append(processed_text)
                    page_contents.append({
                        'page_number': page_num,
                        'content': processed_text,
                        'original_text': page_text,  # Keep original for reference
                        'original_language': self.language,
                        'was_translated': was_translated,
                        'effective_language': effective_language,
                        'has_tables': has_tables,
                        'has_images': has_images
                    })

            # Create document
            doc_id = f"upload_{hashlib.md5(str(file_path).encode()).hexdigest()[:8]}"

            # Check if any pages were translated
            was_translated = any(p.get('was_translated', False) for p in page_contents)
            
            return Document(
                id=doc_id,
                filename=file_path.name,
                content="\n\n".join(full_content),
                metadata={
                    'file_type': 'pdf',
                    'total_pages': len(page_contents),
                    'file_size': file_path.stat().st_size,
                    'original_language': self.language,
                    'was_translated': was_translated,
                    'effective_language': 'en' if was_translated else self.language
                },
                source='upload',
                processed_at=datetime.now().isoformat(),
                page_contents=page_contents,
                workflow_id=workflow_id
            )

        except Exception as e:
            logger.warning(f"pymupdf4llm failed, falling back to PyPDF2: {e}")

            # Fallback to PyPDF2
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)

                full_content = []
                page_contents = []

                for page_num, page in enumerate(pdf_reader.pages):
                    text = page.extract_text()
                    
                    # Translate if German
                    was_translated = False
                    if self.language == 'de' and self.translator and self.translator.is_available():
                        try:
                            text = self.translator.translate_text(text, 'DE', 'EN-US')
                            was_translated = True
                        except TranslationError as e:
                            logger.error(f"Translation failed: {e}")
                            raise
                    
                    # Preprocess
                    from .enhanced_preprocessing import enhanced_preprocessor
                    preserve_german = (self.language == 'de' and not was_translated)
                    processed_text = enhanced_preprocessor.preprocess_text(
                        text, 
                        preserve_german_chars=preserve_german
                    )

                    if processed_text.strip():
                        full_content.append(processed_text)
                        page_contents.append({
                            'page_number': page_num,
                            'content': processed_text,
                            'was_translated': was_translated
                        })

                doc_id = f"upload_{hashlib.md5(str(file_path).encode()).hexdigest()[:8]}"

                return Document(
                    id=doc_id,
                    filename=file_path.name,
                    content="\n\n".join(full_content),
                    metadata={
                        'file_type': 'pdf',
                        'total_pages': len(pdf_reader.pages),
                        'file_size': file_path.stat().st_size
                    },
                    source='upload',
                    processed_at=datetime.now().isoformat(),
                    page_contents=page_contents,
                    workflow_id=workflow_id
                )

    def _process_docx(self, file_path: Path, workflow_id: Optional[str] = None) -> Document:
        """Extract text from DOCX"""
        logger.info(f"Processing DOCX: {file_path}")

        doc = docx.Document(str(file_path))

        full_content = []
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                processed_text = self._preprocess_text(paragraph.text)
                full_content.append(processed_text)

        # Extract tables
        for table in doc.tables:
            table_text = []
            for row in table.rows:
                row_text = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if row_text:
                    table_text.append(" | ".join(row_text))
            if table_text:
                full_content.append("\n".join(table_text))

        doc_id = f"upload_{hashlib.md5(str(file_path).encode()).hexdigest()[:8]}"

        return Document(
            id=doc_id,
            filename=file_path.name,
            content="\n\n".join(full_content),
            metadata={
                'file_type': 'docx',
                'file_size': file_path.stat().st_size
            },
            source='upload',
            processed_at=datetime.now().isoformat(),
            workflow_id=workflow_id
        )

    def _process_text(self, file_path: Path, workflow_id: Optional[str] = None) -> Document:
        """Process plain text file"""
        logger.info(f"Processing text file: {file_path}")

        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()

        processed_content = self._preprocess_text(content)
        doc_id = f"upload_{hashlib.md5(str(file_path).encode()).hexdigest()[:8]}"

        return Document(
            id=doc_id,
            filename=file_path.name,
            content=processed_content,
            metadata={
                'file_type': 'txt',
                'file_size': file_path.stat().st_size
            },
            source='upload',
            processed_at=datetime.now().isoformat(),
            workflow_id=workflow_id
        )

    def _preprocess_text(self, text: str, pdf_path: str = None, page_data: Dict = None) -> str:
        """Preprocess text matching notebook pipeline: unidecode → fix_broken_line → remove_citations"""
        from .enhanced_preprocessing import enhanced_preprocessor

        return enhanced_preprocessor.preprocess_text(text, preserve_german_chars=False)

    def search_pubmed(self, query: str, count: int = 10,
                     search_field: str = "Title/Abstract",
                     date_range: Optional[str] = None) -> List[Dict]:
        """Search PubMed and return document metadata"""
        logger.info(f"Searching PubMed: '{query}' (field: {search_field}, count: {count})")

        # Build search query based on field - improved for better relevance
        field_mapping = {
            "Title/Abstract": "[Title/Abstract]",
            "Title": "[Title]",
            "Abstract": "[Abstract]",
            "All Fields": "",
            "Author": "[Author]",
            "Journal": "[Journal]",
            "MeSH Terms": "[MeSH Terms]"
        }

        field_suffix = field_mapping.get(search_field, "[Title/Abstract]")  # Default to title/abstract

        # Clean and format the query for better results
        clean_query = query.strip()
        if not clean_query:
            return []

        # Use title/abstract as default for better relevance
        if field_suffix:
            formatted_query = f"{clean_query}{field_suffix}"
        else:
            formatted_query = f"{clean_query}[Title/Abstract]"

        # Add date range if provided
        if date_range:
            formatted_query += f" AND {date_range}[dp]"

        # Search PubMed with improved parameters for relevance
        search_url = f"{self.pubmed_base_url}esearch.fcgi"
        search_params = {
            'db': 'pubmed',
            'term': formatted_query,
            'retmax': count,
            'retmode': 'json',
            'sort': 'relevance',  # Sort by relevance instead of chronological
            'email': self.pubmed_email
        }

        logger.info(f"Final PubMed query: '{formatted_query}'")

        try:
            search_response = requests.get(search_url, params=search_params, timeout=10)
            search_data = search_response.json()

            id_list = search_data.get('esearchresult', {}).get('idlist', [])

            if not id_list:
                logger.warning("No PubMed results found for query")
                return []

            logger.info(f"Found {len(id_list)} PubMed articles")

            # Fetch details for each article
            return self._fetch_pubmed_details(id_list)

        except Exception as e:
            logger.error(f"PubMed search failed: {e}")
            return []

    def _fetch_pubmed_details(self, pmids: List[str]) -> List[Dict]:
        """Fetch detailed information for PubMed IDs"""
        fetch_url = f"{self.pubmed_base_url}efetch.fcgi"

        documents = []
        for pmid in pmids:
            params = {
                'db': 'pubmed',
                'id': pmid,
                'retmode': 'xml',
                'email': self.pubmed_email
            }

            try:
                response = requests.get(fetch_url, params=params, timeout=10)
                doc_data = self._parse_pubmed_xml(response.text, pmid)
                if doc_data:
                    documents.append(doc_data)

            except Exception as e:
                logger.error(f"Failed to fetch PubMed document {pmid}: {e}")

        return documents

    def _parse_pubmed_xml(self, xml_text: str, pmid: str) -> Optional[Dict]:
        """Parse PubMed XML response"""
        import xml.etree.ElementTree as ET

        try:
            root = ET.fromstring(xml_text)
            article = root.find('.//PubmedArticle')

            if not article:
                return None

            # Extract title
            title_elem = article.find('.//ArticleTitle')
            title = title_elem.text if title_elem is not None else "No title"

            # Extract abstract
            abstract_elem = article.find('.//AbstractText')
            abstract = abstract_elem.text if abstract_elem is not None else ""

            # Extract authors
            authors = []
            for author in article.findall('.//Author'):
                last_name = author.find('LastName')
                first_name = author.find('ForeName')
                if last_name is not None:
                    name = last_name.text
                    if first_name is not None:
                        name = f"{name}, {first_name.text}"
                    authors.append(name)

            # Extract journal
            journal_elem = article.find('.//Journal/Title')
            journal = journal_elem.text if journal_elem is not None else ""

            # Extract publication date
            pub_date_elem = article.find('.//PubDate')
            pub_date = ""
            if pub_date_elem is not None:
                year = pub_date_elem.find('Year')
                month = pub_date_elem.find('Month')
                if year is not None:
                    pub_date = year.text
                    if month is not None:
                        pub_date = f"{month.text} {pub_date}"

            # Extract MeSH terms
            mesh_terms = []
            for mesh in article.findall('.//MeshHeading/DescriptorName'):
                if mesh.text:
                    mesh_terms.append(mesh.text)

            return {
                'pmid': pmid,
                'title': title,
                'abstract': abstract,
                'authors': authors,
                'journal': journal,
                'publication_date': pub_date,
                'mesh_terms': mesh_terms,
                'url': f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            }

        except Exception as e:
            logger.error(f"Failed to parse PubMed XML: {e}")
            return None

    def process_pubmed_document(self, doc_data: Dict, workflow_id: Optional[str] = None) -> Document:
        """Convert PubMed data to Document object"""
        # Combine title and abstract for content
        content_parts = []
        if doc_data.get('title'):
            content_parts.append(f"Title: {doc_data['title']}")
        if doc_data.get('abstract'):
            content_parts.append(f"Abstract: {doc_data['abstract']}")

        content = "\n\n".join(content_parts)
        doc_id = f"pubmed_{doc_data['pmid']}"

        return Document(
            id=doc_id,
            filename=f"PubMed_{doc_data['pmid']}.txt",
            content=self._preprocess_text(content),
            metadata={
                'pmid': doc_data['pmid'],
                'title': doc_data.get('title', ''),
                'authors': doc_data.get('authors', []),
                'journal': doc_data.get('journal', ''),
                'publication_date': doc_data.get('publication_date', ''),
                'mesh_terms': doc_data.get('mesh_terms', []),
                'url': doc_data.get('url', '')
            },
            source='pubmed',
            processed_at=datetime.now().isoformat(),
            workflow_id=workflow_id
        )

    def save_document(self, document: Document) -> str:
        """Save processed document to disk"""
        output_path = self.output_dir / f"{document.id}_processed.json"

        doc_dict = {
            'id': document.id,
            'filename': document.filename,
            'content': document.content,
            'metadata': document.metadata,
            'source': document.source,
            'processed_at': document.processed_at
        }

        if document.page_contents:
            doc_dict['page_contents'] = document.page_contents

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(doc_dict, f, indent=2)

        logger.info(f"Saved document to {output_path}")
        return str(output_path)