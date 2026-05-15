"""
Enhanced Document Preprocessing Module

This module implements the exact preprocessing pipeline from the Jupyter notebook
to ensure consistent document preparation for effective chunking.

Enhanced with German text support and table extraction.

Based on codes/september-refinement/file_preprocessing.ipynb
"""

import re
import logging
from typing import Dict, Any, Optional, List
from unidecode import unidecode
import spacy

logger = logging.getLogger(__name__)

# Load spaCy model for sentence splitting
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    logger.warning("spaCy English model not found. Install with: python -m spacy download en_core_web_sm")
    nlp = None


class EnhancedPreprocessor:
    """Enhanced document preprocessor matching the notebook implementation exactly"""
    
    def __init__(self):
        """Initialize the enhanced preprocessor"""
        self.logger = logging.getLogger(__name__)
    
    def preprocess_text(self, text: str, preserve_german_chars: bool = False) -> str:
        """
        Main preprocessing function matching the notebook implementation exactly.

        Pipeline: unidecode → fix_broken_line → remove_citations

        Args:
            text (str): Raw text to preprocess
            preserve_german_chars (bool): Whether to preserve German umlauts (ä, ü, ö, ß).
                                          Defaults to False to match notebook behavior.

        Returns:
            str: Preprocessed text ready for chunking
        """
        if not text or not text.strip():
            return text

        try:
            # Step 1: Handle special characters
            if preserve_german_chars:
                text = self._normalize_german_text(text)
            else:
                # Notebook behavior - convert all special chars to ASCII
                text = unidecode(text)

            # Step 2: Fix broken lines
            text = self.fix_broken_line(text)

            # Step 3: Remove citations
            text = self.remove_citations(text)

            return text

        except Exception as e:
            self.logger.error(f"Error in preprocessing: {e}")
            return text
    
    def fix_broken_line(self, text: str) -> str:
        """
        Preprocess text by considering a single newline ('\n') as part of the same paragraph,
        but treating double newlines ('\n\n') as the start of a new paragraph.
        
        This is the exact implementation from the notebook.
        
        Args:
            text (str): The input text to preprocess.
            
        Returns:
            str: The preprocessed text with paragraphs properly handled.
        """
        # Step 1: Split text into paragraphs based on double newlines
        paragraphs = text.split('\n\n')
        
        # Step 2: Join lines within each paragraph (removing single newlines)
        processed_paragraphs = [para.replace('\n', ' ') for para in paragraphs]
        
        # Step 3: Rejoin the paragraphs with double newlines to keep paragraph separation
        return '\n\n'.join(processed_paragraphs)
    
    def remove_citations(self, text: str) -> str:
        """
        Removes citation references in the format [citation_number] where citation_number
        can be a single number, a range of numbers, or a comma-separated list of numbers.
        
        This is the exact implementation from the notebook.
        
        Args:
            text (str): The input text containing citations.
            
        Returns:
            str: The text with citations removed.
        """
        # Remove citations and handle punctuation
        cleaned_text = re.sub(r'\s*\[\d+(?:-\d+)?(?:,\s?\d+)*\]\s*', '', text)
        
        # Ensure that any misplaced spaces or multiple spaces are corrected
        cleaned_text = re.sub(r'\s{2,}', ' ', cleaned_text)  # Normalize multiple spaces to one space
        
        # Add a space after punctuation if missing (e.g., "word.sentence" -> "word. sentence")
        cleaned_text = re.sub(r'([.,!?])([^\s])', r'\1 \2', cleaned_text)
        
        # Trim any extra spaces from the beginning or end
        return cleaned_text.strip()

    def remove_page_numbers(self, text: str) -> str:
        """
        Remove standalone page numbers from text (EN + DE).

        Removes patterns like:
        - Standalone numbers on a line (e.g., "42")
        - "Page X of Y" or "Page X"
        - German "Seite X von Y" or "Seite X"
        - Piped page numbers (e.g., "| 42 |")

        Args:
            text (str): The input text containing page numbers.

        Returns:
            str: The text with page numbers removed.
        """
        patterns = [
            r'^\s*\d+\s*$',  # Standalone numbers on a line
            r'^\s*Page\s+\d+(\s+of\s+\d+)?\s*$',  # Page X of Y (English)
            r'^\s*Seite\s+\d+(\s+von\s+\d+)?\s*$',  # Seite X von Y (German)
            r'\|\s*\d+\s*\|',  # Piped page numbers
        ]
        for pattern in patterns:
            text = re.sub(pattern, '', text, flags=re.MULTILINE | re.IGNORECASE)
        return text

    def remove_academic_noise(self, text: str) -> str:
        """
        Remove academic noise: emails, DOIs, PMIDs, affiliation markers.

        Removes patterns like:
        - Email addresses (e.g., "author@university.edu")
        - Superscript affiliation markers (e.g., "¹²³", "*†‡§")
        - DOI references (e.g., "doi: 10.1234/example")
        - PMID references (e.g., "PMID: 12345678")

        Args:
            text (str): The input text containing academic noise.

        Returns:
            str: The text with academic noise removed.
        """
        patterns = [
            # Email addresses
            r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            # Superscript affiliation markers
            r'[¹²³⁴⁵⁶⁷⁸⁹⁰\*†‡§]+',
            # DOI references
            r'doi:\s*\S+',
            r'https?://doi\.org/\S+',
            # PMID references
            r'PMID:\s*\d+',
        ]
        for pattern in patterns:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)
        return text

    def preprocess_for_gpt_extraction(self, text: str, preserve_german_chars: bool = True) -> str:
        """
        Conservative preprocessing applied BEFORE GPT extraction.
        Removes noise so GPT receives cleaner input while preserving structure.

        This method applies filtering before sending text to GPT vision API,
        ensuring cleaner input for table/image extraction.

        Preserved elements (per user preference):
        - Section headers (Abstract, Introduction, Methods, etc.)
        - Figure/Table labels (provide context for GPT)

        Args:
            text (str): Raw extracted text from PDF
            preserve_german_chars (bool): Whether to preserve German umlauts (ä, ü, ö, ß)

        Returns:
            str: Cleaned text ready for GPT vision extraction
        """
        if not text or not text.strip():
            return text

        try:
            # Step 1: Handle special characters (preserve German if requested)
            if preserve_german_chars:
                text = self._normalize_german_text(text)
            else:
                text = unidecode(text)

            # Step 2: Remove citations [1-5], [23], etc.
            text = self.remove_citations(text)

            # Step 3: Remove page numbers (standalone, Page X of Y, Seite X von Y)
            text = self.remove_page_numbers(text)

            # Step 4: Remove academic noise (emails, DOIs, PMIDs, affiliation markers)
            text = self.remove_academic_noise(text)

            # Step 5: Fix broken lines (join single newlines within paragraphs)
            text = self.fix_broken_line(text)

            # Step 6: Normalize whitespace
            text = self._normalize_whitespace(text)

            return text

        except Exception as e:
            self.logger.error(f"Error in pre-GPT preprocessing: {e}")
            return text

    def split_sentences_spacy(self, text: str) -> List[str]:
        """
        Split text into sentences using spaCy.

        This matches the notebook implementation exactly.
        Handles large texts by splitting into smaller segments first to avoid
        spaCy's max_length limit (default 1,000,000 characters).

        Args:
            text (str): Text to split into sentences

        Returns:
            List[str]: List of sentences
        """
        if not nlp:
            # Fallback to simple splitting if spaCy not available
            import re
            sentences = re.split(r'(?<=[.?!])\s+', text)
            return [s.strip() for s in sentences if s.strip()]

        # Check text length against spaCy's max_length limit
        # Use a safe limit slightly below spaCy's default (1,000,000) to have margin
        safe_limit = 900000

        if len(text) <= safe_limit:
            # Text is small enough, process directly
            doc = nlp(text)
            return [sent.text for sent in doc.sents]

        # For large texts, split into smaller segments at paragraph boundaries
        self.logger.info(f"Large text detected ({len(text)} chars), splitting into segments for spaCy processing")

        all_sentences = []

        # Split by double newlines (paragraphs) first
        paragraphs = text.split('\n\n')
        current_segment = ""

        for para in paragraphs:
            # Check if adding this paragraph would exceed the limit
            potential_length = len(current_segment) + len(para) + 2  # +2 for \n\n

            if potential_length > safe_limit and current_segment:
                # Process current segment
                try:
                    doc = nlp(current_segment)
                    all_sentences.extend([sent.text for sent in doc.sents])
                except Exception as e:
                    self.logger.warning(f"spaCy failed on segment, using regex fallback: {e}")
                    # Fallback to regex for this segment
                    segment_sentences = re.split(r'(?<=[.?!])\s+', current_segment)
                    all_sentences.extend([s.strip() for s in segment_sentences if s.strip()])

                current_segment = para
            else:
                # Add to current segment
                if current_segment:
                    current_segment += '\n\n' + para
                else:
                    current_segment = para

        # Process the last segment
        if current_segment:
            # If the last segment is still too large (e.g., single massive paragraph),
            # split it further at sentence boundaries using regex first
            if len(current_segment) > safe_limit:
                self.logger.warning(f"Single segment still too large ({len(current_segment)} chars), using chunked processing")
                # Split into smaller chunks at natural boundaries
                chunk_size = safe_limit - 10000  # Leave some margin
                start = 0
                while start < len(current_segment):
                    end = start + chunk_size
                    if end < len(current_segment):
                        # Try to find a sentence boundary near the end
                        # Look for '. ' or '? ' or '! ' within the last 1000 chars
                        search_start = max(end - 1000, start)
                        last_period = current_segment.rfind('. ', search_start, end)
                        last_question = current_segment.rfind('? ', search_start, end)
                        last_exclaim = current_segment.rfind('! ', search_start, end)
                        best_break = max(last_period, last_question, last_exclaim)
                        if best_break > search_start:
                            end = best_break + 2  # Include the space after punctuation

                    chunk = current_segment[start:end]
                    try:
                        doc = nlp(chunk)
                        all_sentences.extend([sent.text for sent in doc.sents])
                    except Exception as e:
                        self.logger.warning(f"spaCy failed on chunk, using regex fallback: {e}")
                        chunk_sentences = re.split(r'(?<=[.?!])\s+', chunk)
                        all_sentences.extend([s.strip() for s in chunk_sentences if s.strip()])

                    start = end
            else:
                try:
                    doc = nlp(current_segment)
                    all_sentences.extend([sent.text for sent in doc.sents])
                except Exception as e:
                    self.logger.warning(f"spaCy failed on final segment, using regex fallback: {e}")
                    segment_sentences = re.split(r'(?<=[.?!])\s+', current_segment)
                    all_sentences.extend([s.strip() for s in segment_sentences if s.strip()])

        self.logger.info(f"Processed large text into {len(all_sentences)} sentences")
        return all_sentences
    
    def preprocess_document_with_stats(self, text: str) -> Dict[str, Any]:
        """
        Preprocess document and return statistics about the preprocessing.
        
        Args:
            text (str): Raw text to preprocess
            
        Returns:
            Dict[str, Any]: Dictionary containing preprocessed text and statistics
        """
        original_length = len(text)
        original_sentences = len(self.split_sentences_spacy(text))
        
        # Apply preprocessing
        preprocessed_text = self.preprocess_text(text)
        
        final_length = len(preprocessed_text)
        final_sentences = len(self.split_sentences_spacy(preprocessed_text))
        
        # Calculate statistics
        stats = {
            'original_length': original_length,
            'final_length': final_length,
            'characters_removed': original_length - final_length,
            'original_sentences': original_sentences,
            'final_sentences': final_sentences,
            'sentences_changed': original_sentences - final_sentences,
            'compression_ratio': final_length / original_length if original_length > 0 else 1.0,
            'preprocessing_applied': True
        }
        
        return {
            'text': preprocessed_text,
            'stats': stats
        }
    
    def validate_preprocessing(self, original_text: str, preprocessed_text: str) -> Dict[str, Any]:
        """
        Validate that preprocessing was effective.
        
        Args:
            original_text (str): Original text
            preprocessed_text (str): Preprocessed text
            
        Returns:
            Dict[str, Any]: Validation results
        """
        validation = {
            'is_valid': True,
            'issues': [],
            'improvements': []
        }
        
        # Check if text was actually processed
        if original_text == preprocessed_text:
            validation['issues'].append('No preprocessing was applied')
            validation['is_valid'] = False
        
        # Check for citation removal
        original_citations = len(re.findall(r'\[\d+(?:-\d+)?(?:,\s?\d+)*\]', original_text))
        final_citations = len(re.findall(r'\[\d+(?:-\d+)?(?:,\s?\d+)*\]', preprocessed_text))
        
        if original_citations > 0 and final_citations == 0:
            validation['improvements'].append(f'Removed {original_citations} citations')
        elif original_citations > final_citations:
            validation['improvements'].append(f'Reduced citations from {original_citations} to {final_citations}')
        
        # Check for line break fixing
        original_single_newlines = original_text.count('\n') - original_text.count('\n\n') * 2
        final_single_newlines = preprocessed_text.count('\n') - preprocessed_text.count('\n\n') * 2
        
        if original_single_newlines > final_single_newlines:
            validation['improvements'].append(f'Fixed {original_single_newlines - final_single_newlines} broken lines')
        
        # Check for whitespace normalization
        original_multiple_spaces = len(re.findall(r'\s{2,}', original_text))
        final_multiple_spaces = len(re.findall(r'\s{2,}', preprocessed_text))
        
        if original_multiple_spaces > final_multiple_spaces:
            validation['improvements'].append(f'Normalized {original_multiple_spaces - final_multiple_spaces} multiple spaces')
        
        return validation
    
    def _normalize_german_text(self, text: str) -> str:
        """
        Normalize German text while preserving umlauts and special characters.
        
        Args:
            text (str): Text to normalize
            
        Returns:
            str: Normalized text with German characters preserved
        """
        # For German text, we want to preserve umlauts and eszett
        # Only normalize other special characters that might cause issues
        
        # Define German characters to preserve
        german_chars = ['ä', 'ö', 'ü', 'ß', 'Ä', 'Ö', 'Ü']
        
        # Create a mapping for temporary replacement
        temp_mapping = {}
        normalized_text = text
        
        # Temporarily replace German characters with unique placeholders
        for i, char in enumerate(german_chars):
            placeholder = f"__GERMAN_CHAR_{i}__"
            temp_mapping[placeholder] = char
            normalized_text = normalized_text.replace(char, placeholder)
        
        # Apply unidecode to normalize other special characters
        normalized_text = unidecode(normalized_text)
        
        # Restore German characters
        for placeholder, char in temp_mapping.items():
            normalized_text = normalized_text.replace(placeholder, char)
        
        return normalized_text
    
    def _normalize_whitespace(self, text: str) -> str:
        """
        Normalize whitespace while preserving structure.
        
        Args:
            text (str): Text to normalize
            
        Returns:
            str: Text with normalized whitespace
        """
        # Normalize multiple spaces to single space
        text = re.sub(r' +', ' ', text)
        
        # Normalize multiple newlines to double newlines
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Remove trailing whitespace from lines
        lines = text.split('\n')
        lines = [line.rstrip() for line in lines]
        
        return '\n'.join(lines).strip()
    
    def extract_and_format_tables(self, text: str) -> str:
        """
        Extract and format tables from markdown text.
        
        Args:
            text (str): Text that may contain markdown tables
            
        Returns:
            str: Text with properly formatted tables
        """
        # Pattern to match markdown tables
        table_pattern = r'(\|.*\|(?:\n\|.*\|)*)'
        
        def format_table(match):
            table_text = match.group(1)
            lines = table_text.strip().split('\n')
            
            if len(lines) < 2:
                return table_text
            
            # Format table with proper spacing
            formatted_lines = []
            for line in lines:
                # Clean up table row
                cells = [cell.strip() for cell in line.split('|')]
                # Remove empty cells at start/end
                if cells and not cells[0]:
                    cells = cells[1:]
                if cells and not cells[-1]:
                    cells = cells[:-1]
                
                if cells:
                    formatted_line = ' | '.join(cells)
                    formatted_lines.append(f"| {formatted_line} |")
            
            # Add table markers
            if formatted_lines:
                return f"\n\nTABLE_START\n" + '\n'.join(formatted_lines) + f"\nTABLE_END\n\n"
            
            return table_text
        
        # Replace tables with formatted versions
        formatted_text = re.sub(table_pattern, format_table, text, flags=re.MULTILINE)
        
        return formatted_text
    
    def preprocess_text_with_tables(self, text: str, preserve_german_chars: bool = True) -> str:
        """
        Preprocess text with special table handling.
        
        Args:
            text (str): Raw text to preprocess
            preserve_german_chars (bool): Whether to preserve German umlauts
            
        Returns:
            str: Preprocessed text with formatted tables
        """
        if not text or not text.strip():
            return text
        
        try:
            # Step 1: Extract and format tables first
            text = self.extract_and_format_tables(text)
            
            # Step 2: Apply standard preprocessing
            text = self.preprocess_text(text, preserve_german_chars)
            
            return text
            
        except Exception as e:
            self.logger.error(f"Error in table-aware preprocessing: {e}")
            return text
    
    def preprocess_text_with_gpt_extraction(self, text: str, pdf_path: str = None, 
                                          page_data: Dict = None, preserve_german_chars: bool = True) -> str:
        """
        Preprocess text with GPT-based table and image extraction.
        
        Args:
            text (str): Raw text to preprocess
            pdf_path (str): Path to PDF file for GPT extraction
            page_data (Dict): Page data from pymupdf4llm
            preserve_german_chars (bool): Whether to preserve German umlauts
            
        Returns:
            str: Preprocessed text with GPT extractions
        """
        if not text or not text.strip():
            return text
        
        try:
            # Import GPT extractor
            from .gpt_table_extractor import gpt_extractor
            
            # Check if GPT extraction is available
            if gpt_extractor.is_available() and pdf_path and page_data:
                self.logger.info("Using GPT extraction for tables and images")
                
                # Process page with GPT extraction
                gpt_enhanced_text = gpt_extractor.process_page_with_gpt_extraction(
                    pdf_path, page_data
                )
                
                # Use GPT-enhanced text if available
                if gpt_enhanced_text and gpt_enhanced_text.strip():
                    text = gpt_enhanced_text
                    self.logger.info("GPT extraction completed successfully")
                else:
                    self.logger.warning("GPT extraction failed, using original text")
            else:
                if not gpt_extractor.is_available():
                    self.logger.info("GPT extraction not available, using standard preprocessing")
                else:
                    self.logger.info("No PDF path or page data provided, using standard preprocessing")
            
            # Apply standard preprocessing
            text = self.preprocess_text_with_tables(text, preserve_german_chars)
            
            return text
            
        except Exception as e:
            self.logger.error(f"Error in GPT-enhanced preprocessing: {e}")
            # Fallback to standard preprocessing
            return self.preprocess_text_with_tables(text, preserve_german_chars)


# Global instance for easy access
enhanced_preprocessor = EnhancedPreprocessor()


def preprocess_text(text: str) -> str:
    """
    Convenience function for text preprocessing.
    Matches notebook: unidecode → fix_broken_line → remove_citations.

    Args:
        text (str): Text to preprocess

    Returns:
        str: Preprocessed text
    """
    return enhanced_preprocessor.preprocess_text(text, preserve_german_chars=False)


def fix_broken_line(text: str) -> str:
    """
    Convenience function for fixing broken lines.
    
    Args:
        text (str): Text to fix
        
    Returns:
        str: Fixed text
    """
    return enhanced_preprocessor.fix_broken_line(text)


def remove_citations(text: str) -> str:
    """
    Convenience function for removing citations.
    
    Args:
        text (str): Text to clean
        
    Returns:
        str: Cleaned text
    """
    return enhanced_preprocessor.remove_citations(text)


def split_sentences_spacy(text: str) -> List[str]:
    """
    Convenience function for sentence splitting.
    
    Args:
        text (str): Text to split
        
    Returns:
        List[str]: List of sentences
    """
    return enhanced_preprocessor.split_sentences_spacy(text)