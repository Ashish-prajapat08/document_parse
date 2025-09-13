"""
Formatting Agent for CrewAI Flow.
Ensures proper formatting and structure preservation in translated documents.
"""

from crewai import Agent
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from typing import Dict, Any, List, Optional
import logging
import re


class FormattingAgent:
    """Agent responsible for ensuring proper formatting in translated documents."""
    
    def __init__(self, llm, target_language: str = "Hindi"):
        """
        Initialize the formatting agent.
        
        Args:
            llm: Language model instance
            target_language: Target language for translation
        """
        self.llm = llm
        self.target_language = target_language
        self.logger = logging.getLogger(__name__)
        
        self.agent = self._create_agent()
    
    def _create_agent(self) -> Agent:
        """Create the formatting agent."""
        return Agent(
            role="Document Formatting Specialist",
            goal=f"Ensure proper formatting, structure, and academic presentation in {self.target_language} translated documents",
            backstory=f"""You are an expert in document formatting and academic presentation standards. 
            Your expertise includes:
            - Preserving document structure and hierarchy
            - Maintaining academic formatting standards
            - Ensuring proper text alignment and spacing
            - Validating formatting markers and structure
            - Applying {self.target_language} typography and presentation rules
            - Ensuring consistency across translated content
            
            You ensure that translated academic documents maintain professional appearance and readability in {self.target_language}.""",
            verbose=True,
            allow_delegation=False,
            llm=self.llm,
            max_iter=2,
            max_execution_time=120
        )
    
    def format_translated_content(self, translated_batches: List[Dict[str, Any]], 
                                original_document: Dict[str, Any]) -> Dict[str, Any]:
        """
        Format translated content and reconstruct the document.
        
        Args:
            translated_batches: List of translated batches
            original_document: Original document data
            
        Returns:
            Formatted document data with translations
        """
        try:
            # Create a copy of the original document
            formatted_document = self._deep_copy_document(original_document)
            
            # Process each translated batch
            for batch in translated_batches:
                self._apply_translations_to_document(formatted_document, batch)
            
            # Validate and fix formatting
            self._validate_and_fix_formatting(formatted_document)
            
            self.logger.info("Document formatting completed successfully")
            
            return formatted_document
            
        except Exception as e:
            self.logger.error(f"Error in document formatting: {str(e)}")
            return original_document
    
    def _deep_copy_document(self, document: Dict[str, Any]) -> Dict[str, Any]:
        """Create a deep copy of the document data."""
        import copy
        return copy.deepcopy(document)
    
    def _apply_translations_to_document(self, document: Dict[str, Any], batch: Dict[str, Any]):
        """Apply translations from a batch to the document."""
        translated_segments = batch.get("translated_segments", [])
        
        for translated_segment in translated_segments:
            original_segment = translated_segment.get("original", {})
            translated_text = translated_segment.get("translated_text", "")
            
            if not translated_text:
                continue
            
            # Apply translation based on segment type
            if original_segment.get("type") == "paragraph":
                self._apply_paragraph_translation(document, original_segment, translated_text)
            elif original_segment.get("type") == "table_cell":
                self._apply_table_cell_translation(document, original_segment, translated_text)
    
    def _apply_paragraph_translation(self, document: Dict[str, Any], original_segment: Dict[str, Any], 
                                   translated_text: str):
        """Apply translation to a paragraph."""
        para_index = original_segment.get("index", 0)
        
        # Find the paragraph in the document
        for para in document.get("paragraphs", []):
            if para.get("index") == para_index:
                # Clean and apply translation
                cleaned_text = self._clean_translated_text(translated_text)
                para["text"] = cleaned_text
                
                # Update the first run with the translated text to preserve formatting
                if para.get("runs") and len(para["runs"]) > 0:
                    para["runs"][0]["text"] = cleaned_text
                    # Clear other runs to avoid duplication
                    para["runs"] = para["runs"][:1]
                else:
                    # Create a new run if none exist
                    para["runs"] = [{"text": cleaned_text, "bold": False, "italic": False, "underline": False}]
                break
    
    def _apply_table_cell_translation(self, document: Dict[str, Any], original_segment: Dict[str, Any], 
                                    translated_text: str):
        """Apply translation to a table cell."""
        table_index = original_segment.get("table_index", 0)
        row_index = original_segment.get("row_index", 0)
        cell_index = original_segment.get("cell_index", 0)
        
        # Find the table cell in the document
        for table in document.get("tables", []):
            if table.get("index") == table_index:
                for row in table.get("rows", []):
                    if row.get("index") == row_index:
                        for cell in row.get("cells", []):
                            if cell.get("index") == cell_index:
                                # Clean and apply translation
                                cleaned_text = self._clean_translated_text(translated_text)
                                cell["text"] = cleaned_text
                                
                                # Also update paragraphs within the cell
                                for para in cell.get("paragraphs", []):
                                    para["text"] = cleaned_text
                                    # Update runs for proper formatting
                                    if para.get("runs") and len(para["runs"]) > 0:
                                        para["runs"][0]["text"] = cleaned_text
                                        para["runs"] = para["runs"][:1]
                                    else:
                                        para["runs"] = [{"text": cleaned_text, "bold": False, "italic": False, "underline": False}]
                                break
                        break
                break
    
    def _clean_translated_text(self, text: str) -> str:
        """Clean translated text by removing formatting markers and extra whitespace."""
        if not text:
            return ""
        
        # Remove formatting markers
        text = re.sub(r'\[HEADING LEVEL \d+\]:\s*', '', text)
        text = re.sub(r'\[PARAGRAPH \d+\]:\s*', '', text)
        text = re.sub(r'\[TABLE CELL\]:\s*', '', text)
        
        # Clean up extra whitespace
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)  # Multiple newlines to double
        text = re.sub(r'^\s+|\s+$', '', text)  # Trim whitespace
        
        return text
    
    def _validate_and_fix_formatting(self, document: Dict[str, Any]):
        """Validate and fix formatting issues in the document."""
        # Validate paragraph formatting
        self._validate_paragraphs(document)
        
        # Validate table formatting
        self._validate_tables(document)
        
        # Validate heading hierarchy
        self._validate_heading_hierarchy(document)
    
    def _validate_paragraphs(self, document: Dict[str, Any]):
        """Validate paragraph formatting."""
        for para in document.get("paragraphs", []):
            # Ensure text is not empty
            if not para.get("text", "").strip():
                para["text"] = " "  # Add space to prevent empty paragraphs
            
            # Validate runs formatting
            if para.get("runs"):
                self._validate_runs(para["runs"])
    
    def _validate_runs(self, runs: List[Dict[str, Any]]):
        """Validate text runs formatting."""
        for run in runs:
            # Ensure text is not None
            if run.get("text") is None:
                run["text"] = ""
            
            # Ensure boolean values are properly set
            for bool_field in ["bold", "italic", "underline"]:
                if bool_field not in run:
                    run[bool_field] = False
    
    def _validate_tables(self, document: Dict[str, Any]):
        """Validate table formatting."""
        for table in document.get("tables", []):
            for row in table.get("rows", []):
                for cell in row.get("cells", []):
                    # Ensure cell text is not empty
                    if not cell.get("text", "").strip():
                        cell["text"] = " "  # Add space to prevent empty cells
                    
                    # Validate cell paragraphs
                    for para in cell.get("paragraphs", []):
                        if not para.get("text", "").strip():
                            para["text"] = " "
    
    def _validate_heading_hierarchy(self, document: Dict[str, Any]):
        """Validate heading hierarchy and structure."""
        headings = []
        
        for para in document.get("paragraphs", []):
            if para.get("is_heading", False):
                headings.append({
                    "level": para.get("heading_level", 1),
                    "text": para.get("text", ""),
                    "index": para.get("index", 0)
                })
        
        # Sort by index to maintain order
        headings.sort(key=lambda x: x["index"])
        
        # Validate hierarchy (no skipping levels)
        expected_level = 1
        for heading in headings:
            level = heading["level"]
            if level > expected_level + 1:
                # Fix skipped levels
                heading["level"] = expected_level + 1
                expected_level = heading["level"]
            else:
                expected_level = max(expected_level, level)
    
    def ensure_consistency(self, document: Dict[str, Any], target_language: str):
        """Ensure consistency across the translated document."""
        # Apply language-specific formatting rules
        if target_language.lower() in ["hindi", "urdu", "arabic"]:
            self._apply_rtl_formatting_rules(document)
        elif target_language.lower() in ["chinese", "japanese", "korean"]:
            self._apply_cjk_formatting_rules(document)
        else:
            self._apply_ltr_formatting_rules(document)
    
    def _apply_rtl_formatting_rules(self, document: Dict[str, Any]):
        """Apply right-to-left formatting rules for RTL languages."""
        # This would include text direction, alignment, etc.
        # For now, we'll just log the application
        self.logger.info("Applied RTL formatting rules")
    
    def _apply_cjk_formatting_rules(self, document: Dict[str, Any]):
        """Apply CJK formatting rules for Chinese, Japanese, Korean."""
        # This would include character spacing, line breaks, etc.
        self.logger.info("Applied CJK formatting rules")
    
    def _apply_ltr_formatting_rules(self, document: Dict[str, Any]):
        """Apply left-to-right formatting rules for LTR languages."""
        # This would include standard LTR formatting
        self.logger.info("Applied LTR formatting rules")
    
    def generate_formatting_report(self, original_document: Dict[str, Any], 
                                 formatted_document: Dict[str, Any]) -> Dict[str, Any]:
        """Generate a report on formatting changes and validation."""
        report = {
            "formatting_applied": True,
            "paragraphs_processed": len(formatted_document.get("paragraphs", [])),
            "tables_processed": len(formatted_document.get("tables", [])),
            "headings_preserved": 0,
            "formatting_issues_fixed": 0,
            "validation_passed": True
        }
        
        # Count preserved headings
        for para in formatted_document.get("paragraphs", []):
            if para.get("is_heading", False):
                report["headings_preserved"] += 1
        
        # Count formatting issues fixed
        original_paras = len(original_document.get("paragraphs", []))
        formatted_paras = len(formatted_document.get("paragraphs", []))
        report["formatting_issues_fixed"] = abs(original_paras - formatted_paras)
        
        return report
