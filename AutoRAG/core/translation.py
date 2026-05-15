"""
Translation Module for Document Processing

This module provides German-to-English translation using the DeepL API.
Preserves markdown formatting including tables, lists, and structure.
"""

import os
import logging
from typing import List, Optional
from pathlib import Path

try:
    import deepl
    DEEPL_AVAILABLE = True
except ImportError:
    DEEPL_AVAILABLE = False
    logging.warning("DeepL library not available. Install with: pip install deepl")

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()


class TranslationError(Exception):
    """Raised when translation fails"""
    pass


class DocumentTranslator:
    """
    Handles document translation using DeepL API.
    
    Supports:
    - Markdown format preservation
    - Large text handling with chunking
    - Medical terminology accuracy
    """
    
    def __init__(self):
        """Initialize the DeepL translator"""
        self.translator = None
        self.api_key = os.getenv("DEEPL_API_KEY")
        
        if not DEEPL_AVAILABLE:
            logger.warning("DeepL library not installed")
            return
        
        if not self.api_key:
            logger.warning("DEEPL_API_KEY not found in environment variables")
            return
        
        try:
            self.translator = deepl.Translator(self.api_key)
            # Test API key validity
            usage = self.translator.get_usage()
            logger.info(f"✅ DeepL translator initialized. Usage: {usage.character.count}/{usage.character.limit} characters")
        except Exception as e:
            logger.error(f"Failed to initialize DeepL translator: {e}")
            self.translator = None
    
    def is_available(self) -> bool:
        """Check if DeepL translation is available"""
        return self.translator is not None
    
    def translate_text(self, text: str, source_lang: str = 'DE', target_lang: str = 'EN-US') -> str:
        """
        Translate text using DeepL API with format preservation.
        
        Args:
            text (str): Text to translate (can include markdown)
            source_lang (str): Source language code ('DE' for German)
            target_lang (str): Target language code ('EN-US' or 'EN-GB')
            
        Returns:
            str: Translated text with preserved formatting
            
        Raises:
            TranslationError: If translation fails
        """
        if not self.is_available():
            raise TranslationError(
                "DeepL translation is not available. Please install 'deepl' package and set DEEPL_API_KEY in .env file."
            )
        
        if not text or not text.strip():
            return text
        
        # If source and target are the same, return original
        if source_lang.upper().startswith(target_lang[:2].upper()):
            logger.info("Source and target languages are the same, skipping translation")
            return text
        
        try:
            logger.info(f"Translating {len(text)} characters from {source_lang} to {target_lang}...")
            
            # Split text into manageable chunks (DeepL has size limits)
            chunks = self._split_text_for_translation(text)
            translated_chunks = []
            
            for i, chunk in enumerate(chunks):
                if not chunk.strip():
                    translated_chunks.append(chunk)
                    continue
                
                logger.info(f"Translating chunk {i+1}/{len(chunks)} ({len(chunk)} chars)...")
                
                try:
                    # Note: formality parameter is only supported for certain target languages
                    # For EN-US/EN-GB, formality is not supported
                    result = self.translator.translate_text(
                        chunk,
                        source_lang=source_lang,
                        target_lang=target_lang,
                        preserve_formatting=True,  # KEY: Preserve markdown tables and structure
                        tag_handling='xml'  # Preserve structure markers
                    )
                    
                    translated_chunks.append(result.text)
                    logger.info(f"✅ Chunk {i+1} translated successfully")
                    
                except deepl.DeepLException as e:
                    raise TranslationError(f"DeepL API error on chunk {i+1}: {str(e)}")
            
            # Combine translated chunks
            translated_text = '\n\n'.join(translated_chunks)
            logger.info(f"✅ Translation complete: {len(text)} → {len(translated_text)} characters")
            
            return translated_text
            
        except deepl.AuthorizationException:
            raise TranslationError(
                "DeepL API authentication failed. Please check your DEEPL_API_KEY in .env file."
            )
        except deepl.QuotaExceededException:
            raise TranslationError(
                "DeepL API quota exceeded. Please check your account at https://www.deepl.com/pro-account"
            )
        except deepl.DeepLException as e:
            raise TranslationError(f"DeepL API error: {str(e)}")
        except Exception as e:
            logger.error(f"Unexpected error during translation: {e}")
            raise TranslationError(f"Translation failed: {str(e)}")
    
    def _split_text_for_translation(self, text: str, max_chars: int = 30000) -> List[str]:
        """
        Split text into chunks for DeepL API while respecting markdown structure.
        
        DeepL API has a limit of ~130K characters per request, but we use 30K for safety
        and to avoid timeouts. Splits on paragraph boundaries to maintain structure.
        
        Args:
            text (str): Text to split
            max_chars (int): Maximum characters per chunk
            
        Returns:
            List[str]: List of text chunks
        """
        if len(text) <= max_chars:
            return [text]
        
        # Split on double newlines (paragraphs) to maintain structure
        paragraphs = text.split('\n\n')
        chunks = []
        current_chunk = []
        current_length = 0
        
        for para in paragraphs:
            para_length = len(para)
            
            # If single paragraph exceeds limit, split it further
            if para_length > max_chars:
                # Save current chunk if exists
                if current_chunk:
                    chunks.append('\n\n'.join(current_chunk))
                    current_chunk = []
                    current_length = 0
                
                # Split large paragraph on single newlines
                sentences = para.split('\n')
                for sentence in sentences:
                    if len(sentence) > max_chars:
                        # If even a single sentence is too long, split on sentence boundaries
                        sub_sentences = sentence.split('. ')
                        for sub in sub_sentences:
                            if current_length + len(sub) > max_chars:
                                if current_chunk:
                                    chunks.append('\n\n'.join(current_chunk))
                                current_chunk = [sub]
                                current_length = len(sub)
                            else:
                                current_chunk.append(sub)
                                current_length += len(sub)
                    else:
                        if current_length + len(sentence) > max_chars:
                            chunks.append('\n\n'.join(current_chunk))
                            current_chunk = [sentence]
                            current_length = len(sentence)
                        else:
                            current_chunk.append(sentence)
                            current_length += len(sentence)
            
            elif current_length + para_length > max_chars:
                # Save current chunk and start new one
                if current_chunk:
                    chunks.append('\n\n'.join(current_chunk))
                current_chunk = [para]
                current_length = para_length
            else:
                current_chunk.append(para)
                current_length += para_length + 2  # +2 for \n\n
        
        # Add remaining chunk
        if current_chunk:
            chunks.append('\n\n'.join(current_chunk))
        
        logger.info(f"Split text into {len(chunks)} chunks for translation")
        return chunks
    
    def get_usage_info(self) -> Optional[dict]:
        """
        Get current DeepL API usage information.
        
        Returns:
            dict: Usage information or None if not available
        """
        if not self.is_available():
            return None
        
        try:
            usage = self.translator.get_usage()
            return {
                'character_count': usage.character.count,
                'character_limit': usage.character.limit,
                'usage_percent': (usage.character.count / usage.character.limit * 100) if usage.character.limit else 0
            }
        except Exception as e:
            logger.error(f"Failed to get usage info: {e}")
            return None


# Global translator instance
_translator = None

def get_translator() -> DocumentTranslator:
    """Get or create global translator instance"""
    global _translator
    if _translator is None:
        _translator = DocumentTranslator()
    return _translator

