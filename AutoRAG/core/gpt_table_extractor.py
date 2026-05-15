"""
Vision Table and Image Extractor Module

This module implements vision API calls for extracting information from tables and images
in PDF documents. Supports both OpenAI GPT-4o-mini and local Ollama vision models
(Qwen2.5-VL, Llama 3.2 Vision).

Based on codes/september-refinement/0_preprocessing_and_chunking.ipynb
"""

import os
import base64
import logging
import requests
from typing import Optional, Dict, Any, List
from pathlib import Path
import fitz  # PyMuPDF
from PIL import Image
import io

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logging.warning("OpenAI library not available. Install with: pip install openai")

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()


class GPTTableExtractor:
    """
    Extract information from tables and images using vision models.

    Supports:
    - OpenAI GPT-4o-mini (when USE_LOCAL_MODELS=false)
    - Ollama vision models: Qwen2.5-VL, Llama 3.2 Vision (when USE_LOCAL_MODELS=true)
    - Multi-language support (German and English)
    """

    # Vision extraction prompts for different languages
    VISION_PROMPTS = {
        'de': {
            'analysis': (
                "Analysieren Sie das Bild und extrahieren Sie NUR die Informationen aus Tabellen und Abbildungen. "
                "Ignorieren Sie regulären Text. "
                "Für Tabellen: Extrahieren Sie alle Daten in einem strukturierten Format mit exakten Werten. "
                "Für Abbildungen: Beschreiben Sie den Inhalt und die medizinischen Informationen. "
                "Verwenden Sie deutsche medizinische Terminologie. "
                "Antworten Sie auf Deutsch."
            ),
            'integration': (
                "Bitte integrieren Sie den folgenden ursprünglichen Text mit den extrahierten {content_description} nahtlos zu einem kohärenten, fließenden Dokument.\n\n"
                "**URSPRÜNGLICHER TEXT:**\n{original_text}\n\n"
                "**EXTRAHIERTE {content_description_upper}:**\n{extracted_content}\n\n"
                "**ANWEISUNGEN:**\n"
                "1. Erstellen Sie ein nahtlos integriertes Dokument, das den ursprünglichen Text mit den extrahierten Informationen kombiniert\n"
                "2. Stellen Sie sicher, dass der Text natürlich fließt und keine abrupten Übergänge hat\n"
                "3. Bewahren Sie alle wichtigen Informationen aus beiden Quellen\n"
                "4. Verwenden Sie eine konsistente medizinische Terminologie\n"
                "5. Antworten Sie NUR mit dem integrierten Text, ohne zusätzliche Erklärungen"
            )
        },
        'en': {
            'analysis': (
                "Analyze the image and extract ONLY information from tables and figures. "
                "Ignore regular text. "
                "For tables: Extract all data in a structured format with exact values. "
                "For figures: Describe the content and medical information. "
                "Use English medical terminology. "
                "Respond in English."
            ),
            'integration': (
                "Please seamlessly integrate the following original text with the extracted {content_description} into a coherent, flowing document.\n\n"
                "**ORIGINAL TEXT:**\n{original_text}\n\n"
                "**EXTRACTED {content_description_upper}:**\n{extracted_content}\n\n"
                "**INSTRUCTIONS:**\n"
                "1. Create a seamlessly integrated document that combines the original text with the extracted information\n"
                "2. Ensure the text flows naturally without abrupt transitions\n"
                "3. Preserve all important information from both sources\n"
                "4. Use consistent medical terminology\n"
                "5. Respond ONLY with the integrated text, without additional explanations"
            )
        }
    }

    # Content type descriptions for different languages
    CONTENT_DESCRIPTIONS = {
        'de': {
            'tables': 'Tabellen',
            'images': 'Abbildungen',
            'both': 'Tabellen und Abbildungen'
        },
        'en': {
            'tables': 'tables',
            'images': 'figures', 
            'both': 'tables and figures'
        }
    }

    def __init__(self, language: str = 'de'):
        """
        Initialize the vision table extractor.
        
        Args:
            language: Language for prompts and extraction ('de' or 'en')
        """
        self.logger = logging.getLogger(__name__)
        self.language = language if language in self.VISION_PROMPTS else 'de'

        # Force reload environment variables
        load_dotenv(override=True)

        # Determine which vision backend to use
        self.use_ollama_vision = os.getenv("USE_LOCAL_MODELS", "false").lower() == "true"

        if self.use_ollama_vision:
            # Use Ollama for vision tasks
            self.vision_model = os.getenv("OLLAMA_VISION_MODEL", "qwen2.5vl:7b")
            self.ollama_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
            self.client = "ollama"
            self.logger.info(f"✅ Vision extractor initialized with Ollama: {self.vision_model}")
        else:
            # Use OpenAI GPT-4 for vision tasks
            if not OPENAI_AVAILABLE:
                self.logger.error("OpenAI library not available")
                self.client = None
                return

            self.vision_model = os.getenv("GPT_VISION_MODEL", "gpt-4o-mini")
            api_key = os.getenv("OPENAI_API_KEY")

            if not api_key:
                self.logger.error("OPENAI_API_KEY not found in environment variables")
                self.client = None
                return

            try:
                self.client = OpenAI(api_key=api_key)
                self.logger.info(f"✅ Vision extractor initialized with OpenAI: {self.vision_model}")
            except Exception as e:
                self.logger.error(f"Failed to initialize OpenAI client: {e}")
                self.client = None
    
    def is_available(self) -> bool:
        """Check if GPT extraction is available"""
        return self.client is not None
    
    def encode_image(self, image_path: str) -> str:
        """
        Encode image to base64 string.
        
        Args:
            image_path (str): Path to the image file
            
        Returns:
            str: Base64 encoded image string
        """
        try:
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode('utf-8')
        except Exception as e:
            self.logger.error(f"Error encoding image {image_path}: {e}")
            return ""
    
    def convert_page_to_image(self, pdf_path: str, page_number: int, output_dir: str = "./temp_images") -> Optional[str]:
        """
        Convert a PDF page to an image file.
        
        Args:
            pdf_path (str): Path to the PDF file
            page_number (int): Page number to convert (0-based)
            output_dir (str): Directory to save the image
            
        Returns:
            Optional[str]: Path to the saved image file, or None if failed
        """
        try:
            # Create output directory if it doesn't exist
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            
            # Open PDF document
            doc = fitz.open(pdf_path)
            
            if page_number >= len(doc):
                self.logger.error(f"Page {page_number} not found in PDF {pdf_path}")
                doc.close()
                return None
            
            # Get the page
            page = doc[page_number]
            
            # Convert page to image (high resolution)
            mat = fitz.Matrix(2.0, 2.0)  # 2x zoom for better quality
            pix = page.get_pixmap(matrix=mat)
            
            # Generate output filename
            pdf_name = Path(pdf_path).stem
            image_filename = f"{pdf_name}_page_{page_number}.png"
            image_path = Path(output_dir) / image_filename
            
            # Save image
            pix.save(str(image_path))
            
            # Clean up
            pix = None
            doc.close()
            
            self.logger.info(f"Converted page {page_number} to image: {image_path}")
            return str(image_path)
            
        except Exception as e:
            self.logger.error(f"Error converting page {page_number} to image: {e}")
            return None
    
    def get_image_or_table_description_using_gpt(self, image_path: str) -> Optional[str]:
        """
        Get description of image or table using configured vision model.

        Automatically uses either Ollama (Moondream/Llama3.2-Vision) or OpenAI (GPT-4o-mini)
        based on USE_LOCAL_MODELS environment variable.

        Args:
            image_path (str): Path to the image file

        Returns:
            Optional[str]: Description of the image/table, or None if failed
        """
        if not self.is_available():
            self.logger.error("Vision client not available")
            return None

        if self.use_ollama_vision:
            return self._get_description_ollama(image_path)
        else:
            return self._get_description_openai(image_path)

    def _get_description_ollama(self, image_path: str) -> Optional[str]:
        """
        Get description using Ollama vision models (Qwen2.5-VL/Llama3.2-Vision).

        Args:
            image_path (str): Path to the image file

        Returns:
            Optional[str]: Description of the image/table, or None if failed
        """
        try:
            # Encode image to base64
            base64_image = self.encode_image(image_path)
            if not base64_image:
                return None

            # Get language-appropriate prompt for Ollama vision analysis
            prompt = self.VISION_PROMPTS[self.language]['analysis']

            # Call Ollama vision API
            self.logger.info(f"Calling Ollama vision API: {self.vision_model}")
            response = requests.post(
                f"{self.ollama_base_url}/api/generate",
                json={
                    "model": self.vision_model,
                    "prompt": prompt,
                    "images": [base64_image],  # Ollama expects array of base64 images
                    "stream": False,
                    "options": {
                        "temperature": 0.1,  # Low temperature for consistent extraction
                        "num_predict": 4096  # Max tokens
                    }
                },
                timeout=120  # 2 minute timeout for vision tasks
            )

            if response.status_code == 200:
                result = response.json()
                description = result.get("response", "")
                self.logger.info(f"✅ Ollama vision extraction successful from {image_path}")
                return description
            else:
                self.logger.error(f"Ollama vision API error: {response.status_code} - {response.text}")
                return None

        except requests.exceptions.Timeout:
            self.logger.error(f"Ollama vision API timeout for {image_path}")
            return None
        except Exception as e:
            self.logger.error(f"Error with Ollama vision extraction from {image_path}: {e}")
            return None

    def _get_description_openai(self, image_path: str) -> Optional[str]:
        """
        Get description using OpenAI GPT-4o-mini (original implementation).

        Args:
            image_path (str): Path to the image file

        Returns:
            Optional[str]: Description of the image/table, or None if failed
        """
        try:
            # Encode image to base64
            base64_image = self.encode_image(image_path)
            if not base64_image:
                return None

            # Get language-appropriate prompt for OpenAI vision analysis
            prompt = self.VISION_PROMPTS[self.language]['analysis']

            # Make API call
            response = self.client.chat.completions.create(
                model=self.vision_model,  # Use configured GPT model
                messages=[
                    {
                        "role": "system",
                        "content": "Sie sind ein Experte für medizinische Dokumentation und deutsche medizinische Terminologie. Ihre Aufgabe ist es, NUR Tabellen und Abbildungen aus deutschen medizinischen Dokumenten zu extrahieren. IGNORIEREN Sie normalen Text. Extrahieren Sie nur Tabellendaten und Abbildungsbeschreibungen. Verwenden Sie deutsche medizinische Begriffe. Geben Sie KEINE Einleitungen wie 'Das Dokument enthält...' aus."
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}
                            }
                        ]
                    }
                ],
                max_tokens=4096,
                temperature=0.1  # Low temperature for consistent extraction
            )

            description = response.choices[0].message.content
            self.logger.info(f"✅ OpenAI vision extraction successful from {image_path}")
            return description

        except Exception as e:
            self.logger.error(f"Error extracting description from {image_path}: {e}")
            return None
    
    def extract_tables_from_page(self, pdf_path: str, page_number: int, 
                                tables_info: List[Dict], output_dir: str = "./temp_images") -> str:
        """
        Extract table information from a specific page using GPT.
        
        Args:
            pdf_path (str): Path to the PDF file
            page_number (int): Page number (0-based)
            tables_info (List[Dict]): List of table information from pymupdf4llm
            output_dir (str): Directory for temporary images
            
        Returns:
            str: Extracted table descriptions
        """
        if not tables_info:
            return ""
        
        descriptions = []
        
        for table_info in tables_info:
            try:
                # Convert page to image
                image_path = self.convert_page_to_image(pdf_path, page_number, output_dir)
                if not image_path:
                    continue
                
                # Extract table description using GPT
                description = self.get_image_or_table_description_using_gpt(image_path)
                if description:
                    descriptions.append(f"TABLE_EXTRACTION_START\n{description}\nTABLE_EXTRACTION_END")
                
                # Clean up temporary image
                try:
                    os.remove(image_path)
                except:
                    pass
                    
            except Exception as e:
                self.logger.error(f"Error extracting table from page {page_number}: {e}")
                continue
        
        return "\n\n".join(descriptions)
    
    def extract_images_from_page(self, pdf_path: str, page_number: int, 
                               images_info: List[Dict], output_dir: str = "./temp_images") -> str:
        """
        Extract image information from a specific page using GPT.
        
        Args:
            pdf_path (str): Path to the PDF file
            page_number (int): Page number (0-based)
            images_info (List[Dict]): List of image information from pymupdf4llm
            output_dir (str): Directory for temporary images
            
        Returns:
            str: Extracted image descriptions
        """
        if not images_info:
            return ""
        
        descriptions = []
        
        for image_info in images_info:
            try:
                # Convert page to image
                image_path = self.convert_page_to_image(pdf_path, page_number, output_dir)
                if not image_path:
                    continue
                
                # Extract image description using GPT
                description = self.get_image_or_table_description_using_gpt(image_path)
                if description:
                    descriptions.append(f"IMAGE_EXTRACTION_START\n{description}\nIMAGE_EXTRACTION_END")
                
                # Clean up temporary image
                try:
                    os.remove(image_path)
                except:
                    pass
                    
            except Exception as e:
                self.logger.error(f"Error extracting image from page {page_number}: {e}")
                continue
        
        return "\n\n".join(descriptions)
    
    def process_page_with_gpt_extraction(self, pdf_path: str, page_data: Dict, 
                                       output_dir: str = "./temp_images") -> str:
        """
        Process a page with GPT extraction for tables and images.
        Optimized to convert page to image only once.
        Uses smart classification to skip pages without tables/images.
        
        Args:
            pdf_path (str): Path to the PDF file
            page_data (Dict): Page data from pymupdf4llm
            output_dir (str): Directory for temporary images
            
        Returns:
            str: Combined text with GPT extractions
        """
        if not self.is_available():
            self.logger.warning("GPT extraction not available, returning original text")
            return page_data.get('text', '')
        
        page_number = page_data.get('metadata', {}).get('page', 0)
        original_text = page_data.get('text', '')
        
        # Get tables and images info
        tables_info = page_data.get('tables', [])
        images_info = page_data.get('images', [])
        
        # Smart classification: Skip pages without tables or images
        if not self._should_use_gpt_extraction(tables_info, images_info, original_text):
            self.logger.info(f"Skipping GPT extraction for page {page_number} - no tables or images detected")
            return original_text
        
        self.logger.info(f"Processing page {page_number} with GPT extraction - {len(tables_info)} tables, {len(images_info)} images detected")
        
        # Convert page to image only once
        image_path = self.convert_page_to_image(pdf_path, page_number, output_dir)
        if not image_path:
            self.logger.warning(f"Failed to convert page {page_number} to image")
            return original_text
        
        try:
            # Extract description using GPT (handles both tables and images)
            description = self.get_image_or_table_description_using_gpt(image_path)
            
            # Integrate GPT extraction with original text seamlessly
            if description and original_text.strip():
                # Create integrated content by combining original text with extracted content
                integrated_text = self._integrate_extracted_content(original_text, description, tables_info, images_info)
                return integrated_text
            elif description:
                # Only GPT extraction available
                return description
            else:
                # Only original text available
                return original_text
            
        finally:
            # Clean up temporary image
            try:
                os.remove(image_path)
            except:
                pass
    
    def _integrate_extracted_content(self, original_text: str, extracted_content: str, 
                                   tables_info: List[Dict], images_info: List[Dict]) -> str:
        """
        Integrate extracted table/image content with original text seamlessly.
        
        Args:
            original_text (str): Original text from the page
            extracted_content (str): GPT-extracted content from tables/images
            tables_info (List[Dict]): Information about tables on the page
            images_info (List[Dict]): Information about images on the page
            
        Returns:
            str: Integrated text content
        """
        try:
            # Clean and prepare the extracted content
            cleaned_extraction = self._clean_extracted_content(extracted_content)
            
            if not cleaned_extraction:
                return original_text
            
            # Determine the best integration strategy
            if self._has_structured_tables(original_text):
                # If original text has table markers, replace them with extracted content
                integrated_text = self._replace_table_markers_with_extraction(original_text, cleaned_extraction)
            else:
                # If no clear table markers, append extracted content naturally
                integrated_text = self._append_extraction_naturally(original_text, cleaned_extraction, tables_info, images_info)
            
            return integrated_text
            
        except Exception as e:
            self.logger.error(f"Error integrating extracted content: {e}")
            # Fallback: return original text with extracted content appended
            return f"{original_text}\n\n{extracted_content}"
    
    def _clean_extracted_content(self, extracted_content: str) -> str:
        """Clean and format the extracted content"""
        if not extracted_content:
            return ""
        
        # Remove any existing extraction markers
        cleaned = extracted_content.replace("TABLE_EXTRACTION_START", "").replace("TABLE_EXTRACTION_END", "")
        cleaned = cleaned.replace("IMAGE_EXTRACTION_START", "").replace("IMAGE_EXTRACTION_END", "")
        cleaned = cleaned.replace("TABLE_IMAGE_EXTRACTION_START", "").replace("TABLE_IMAGE_EXTRACTION_END", "")
        
        # Clean up whitespace
        cleaned = cleaned.strip()
        
        # Remove redundant introductory phrases more aggressively
        redundant_phrases = [
            "Das Dokument, das Sie bereitgestellt haben, ist",
            "Das bereitgestellte Dokument enthält",
            "Das bereitgestellte Dokument ist",
            "Das vorliegende Dokument ist",
            "Das Dokument enthält",
            "Hier sind die wesentlichen Punkte zusammengefasst:",
            "The document appears to be",
            "The provided document contains",
            "The provided image contains"
        ]
        
        for phrase in redundant_phrases:
            if cleaned.startswith(phrase):
                # Find the first sentence end and remove the redundant part
                sentences = cleaned.split('.', 1)
                if len(sentences) > 1:
                    cleaned = sentences[1].strip()
                    if cleaned.startswith(' '):
                        cleaned = cleaned[1:]
                break
            
            # Also check for phrases in the middle of text
            if phrase in cleaned:
                cleaned = cleaned.replace(phrase, "").strip()
                # Clean up any double spaces or newlines
                cleaned = ' '.join(cleaned.split())
        
        return cleaned
    
    def _has_structured_tables(self, text: str) -> bool:
        """Check if the text contains structured table markers"""
        table_indicators = ['|', 'TABLE_START', 'TABLE_END', '---', '||']
        return any(indicator in text for indicator in table_indicators)
    
    def _replace_table_markers_with_extraction(self, original_text: str, extracted_content: str) -> str:
        """Replace table markers in original text with extracted content"""
        # Find table sections and replace them
        import re
        
        # Pattern to match table-like structures
        table_pattern = r'(\|.*\|(?:\n\|.*\|)*)'
        
        def replace_table(match):
            return f"\n{extracted_content}\n"
        
        # Replace table structures with extracted content
        integrated_text = re.sub(table_pattern, replace_table, original_text, flags=re.MULTILINE)
        
        return integrated_text
    
    def _append_extraction_naturally(self, original_text: str, extracted_content: str, 
                                   tables_info: List[Dict], images_info: List[Dict]) -> str:
        """Append extracted content naturally to the original text using GPT integration"""
        
        # Use GPT to create seamless integration
        integrated_text = self._create_seamless_integration(original_text, extracted_content, tables_info, images_info)
        
        return integrated_text
    
    def _create_seamless_integration(self, original_text: str, extracted_content: str, 
                                   tables_info: List[Dict], images_info: List[Dict]) -> str:
        """Create seamless integration using GPT to combine original and extracted content"""
        
        if not self.client:
            # Fallback to simple concatenation if GPT is not available
            return f"{original_text}\n\n{extracted_content}"
        
        try:
            # Prepare the integration prompt
            integration_prompt = self._create_integration_prompt(original_text, extracted_content, tables_info, images_info)
            
            # Make API call for integration (only supported with OpenAI for now)
            if self.use_ollama_vision:
                # Ollama doesn't support multi-turn integration well, use simple concatenation
                return f"{original_text}\n\n{extracted_content}"

            response = self.client.chat.completions.create(
                model=self.vision_model,  # Use configured GPT model
                messages=[
                    {
                        "role": "system",
                        "content": "Sie sind ein Experte für medizinische Dokumentation und deutsche medizinische Terminologie. Ihre Aufgabe ist es, ursprünglichen Text und extrahierte Tabelleninformationen nahtlos zu integrieren, um ein kohärentes, fließendes Dokument zu erstellen. Verwenden Sie immer die ursprünglichen deutschen Begriffe und medizinischen Fachausdrücke."
                    },
                    {
                        "role": "user",
                        "content": integration_prompt
                    }
                ],
                max_tokens=4096,
                temperature=0.1  # Low temperature for consistent integration
            )
            
            integrated_text = response.choices[0].message.content
            self.logger.info("Successfully created seamless integration using GPT")
            return integrated_text
            
        except Exception as e:
            self.logger.error(f"Error creating seamless integration: {e}")
            # Fallback to simple concatenation
            return f"{original_text}\n\n{extracted_content}"
    
    def _create_integration_prompt(self, original_text: str, extracted_content: str, 
                                 tables_info: List[Dict], images_info: List[Dict]) -> str:
        """Create a language-aware prompt for seamless text integration"""
        
        # Determine content type based on language
        content_descriptions = self.CONTENT_DESCRIPTIONS[self.language]
        
        if tables_info and images_info:
            content_description = content_descriptions['both']
        elif tables_info:
            content_description = content_descriptions['tables']
        elif images_info:
            content_description = content_descriptions['images']
        else:
            content_description = "additional information" if self.language == 'en' else "zusätzliche Informationen"
        
        # Get language-specific integration prompt template
        prompt_template = self.VISION_PROMPTS[self.language]['integration']
        
        # Format the prompt with the actual content
        prompt = prompt_template.format(
            content_description=content_description,
            content_description_upper=content_description.upper(),
            original_text=original_text,
            extracted_content=extracted_content
        )

        return prompt
    
    def set_language(self, language: str) -> None:
        """
        Set the language for prompt templates and extraction.
        
        Args:
            language: Language code ('de' or 'en')
        """
        if language in self.VISION_PROMPTS:
            old_language = self.language
            self.language = language
            self.logger.info(f"Language changed from '{old_language}' to '{language}'")
        else:
            self.logger.warning(f"Unsupported language '{language}', keeping current language '{self.language}'")
    
    def get_supported_languages(self) -> List[str]:
        """Get list of supported language codes."""
        return list(self.VISION_PROMPTS.keys())
    
    def _should_use_gpt_extraction(self, tables_info: List[Dict], images_info: List[Dict], 
                                 original_text: str) -> bool:
        """
        Smart classification to determine if GPT extraction is needed.
        
        Args:
            tables_info (List[Dict]): Information about tables on the page
            images_info (List[Dict]): Information about images on the page
            original_text (str): Original text content of the page
            
        Returns:
            bool: True if GPT extraction should be used, False otherwise
        """
        # Skip if no tables and no images
        if not tables_info and not images_info:
            return False
        
        # Skip if tables are empty or contain no meaningful data
        if tables_info:
            meaningful_tables = 0
            for table in tables_info:
                # Check if table has meaningful content
                if self._has_meaningful_table_content(table):
                    meaningful_tables += 1
            
            if meaningful_tables == 0:
                return False
        
        # Skip if images are empty or contain no meaningful data
        if images_info:
            meaningful_images = 0
            for image in images_info:
                # Check if image has meaningful content
                if self._has_meaningful_image_content(image):
                    meaningful_images += 1
            
            if meaningful_images == 0:
                return False
        
        # If we have meaningful tables or images, use GPT extraction
        return True
    
    def _has_meaningful_table_content(self, table: Dict) -> bool:
        """
        Check if a table contains meaningful content that needs GPT extraction.
        
        Args:
            table (Dict): Table information from pymupdf4llm
            
        Returns:
            bool: True if table has meaningful content
        """
        # Check if table has a bounding box (indicates it was detected)
        if 'bbox' not in table or not table['bbox']:
            return False
        
        # Check if table has reasonable size (not too small)
        bbox = table['bbox']
        if len(bbox) >= 4:
            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]
            # Skip very small tables (likely false positives)
            if width < 50 or height < 50:
                return False
        
        # Check if table has content
        if 'content' in table and table['content']:
            content = table['content'].strip()
            # Skip tables with very little content
            if len(content) < 20:
                return False
            # Skip tables that are mostly empty or contain only separators
            if content.count('|') < 3 and content.count('-') < 2:
                return False
        
        return True
    
    def _has_meaningful_image_content(self, image: Dict) -> bool:
        """
        Check if an image contains meaningful content that needs GPT extraction.
        
        Args:
            image (Dict): Image information from pymupdf4llm
            
        Returns:
            bool: True if image has meaningful content
        """
        # Check if image has a bounding box (indicates it was detected)
        if 'bbox' not in image or not image['bbox']:
            return False
        
        # Check if image has reasonable size (not too small)
        bbox = image['bbox']
        if len(bbox) >= 4:
            width = bbox[2] - bbox[0]
            height = bbox[3] - bbox[1]
            # Skip very small images (likely false positives or decorative elements)
            if width < 100 or height < 100:
                return False
        
        # Check if image has content
        if 'content' in image and image['content']:
            content = image['content'].strip()
            # Skip images with very little content
            if len(content) < 10:
                return False
        
        return True
    
    def cleanup_temp_files(self, output_dir: str = "./temp_images"):
        """Clean up temporary image files"""
        try:
            if os.path.exists(output_dir):
                for file in os.listdir(output_dir):
                    if file.endswith('.png'):
                        os.remove(os.path.join(output_dir, file))
                self.logger.info(f"Cleaned up temporary files in {output_dir}")
        except Exception as e:
            self.logger.error(f"Error cleaning up temp files: {e}")


# Global instance for easy access
gpt_extractor = GPTTableExtractor()


def is_gpt_extraction_available() -> bool:
    """Check if GPT extraction is available"""
    return gpt_extractor.is_available()


def extract_table_with_gpt(image_path: str) -> Optional[str]:
    """Convenience function for table extraction"""
    return gpt_extractor.get_image_or_table_description_using_gpt(image_path)
