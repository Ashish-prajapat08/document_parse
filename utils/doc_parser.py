"""
Document parser for reading and writing DOCX files with formatting preservation.
Handles headings, bold/italic text, tables, citations, footnotes, and references.
"""

from docx import Document
from docx.shared import Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.shared import OxmlElement, qn
from docx.oxml.ns import nsdecls
from docx.oxml import parse_xml
from typing import List, Dict, Any, Tuple, Optional
import re
import logging


class DocumentParser:
    """Handles parsing and reconstruction of DOCX documents with formatting preservation."""
    
    def __init__(self):
        """Initialize the document parser."""
        self.logger = logging.getLogger(__name__)
    
    def parse_document(self, file_path: str) -> Dict[str, Any]:
        """
        Parse a DOCX document and extract content with formatting information.
        
        Args:
            file_path: Path to the input DOCX file
            
        Returns:
            Dictionary containing document structure and content
        """
        try:
            doc = Document(file_path)
            document_data = {
                "paragraphs": [],
                "tables": [],
                "headers": [],
                "footers": [],
                "metadata": self._extract_metadata(doc)
            }
            
            # Parse paragraphs
            for i, paragraph in enumerate(doc.paragraphs):
                if paragraph.text.strip():  # Skip empty paragraphs
                    para_data = self._parse_paragraph(paragraph, i)
                    document_data["paragraphs"].append(para_data)
            
            # Parse tables
            for i, table in enumerate(doc.tables):
                table_data = self._parse_table(table, i)
                document_data["tables"].append(table_data)
            
            # Parse headers and footers
            for section in doc.sections:
                if section.header:
                    header_data = self._parse_header_footer(section.header, "header")
                    document_data["headers"].append(header_data)
                
                if section.footer:
                    footer_data = self._parse_header_footer(section.footer, "footer")
                    document_data["footers"].append(footer_data)
            
            self.logger.info(f"Successfully parsed document: {len(document_data['paragraphs'])} paragraphs, "
                           f"{len(document_data['tables'])} tables")
            
            return document_data
            
        except Exception as e:
            self.logger.error(f"Error parsing document {file_path}: {str(e)}")
            raise
    
    def _parse_paragraph(self, paragraph, index: int) -> Dict[str, Any]:
        """
        Parse a single paragraph with all formatting information.
        
        Args:
            paragraph: docx paragraph object
            index: Paragraph index in document
            
        Returns:
            Dictionary with paragraph data and formatting
        """
        para_data = {
            "index": index,
            "text": paragraph.text,
            "style": paragraph.style.name if paragraph.style else "Normal",
            "alignment": self._get_alignment(paragraph),
            "runs": [],
            "is_heading": self._is_heading(paragraph),
            "heading_level": self._get_heading_level(paragraph),
            "has_footnote": self._has_footnote(paragraph),
            "footnote_refs": self._extract_footnote_refs(paragraph)
        }
        
        # Parse runs (text segments with different formatting)
        for run in paragraph.runs:
            run_data = {
                "text": run.text,
                "bold": run.bold,
                "italic": run.italic,
                "underline": run.underline,
                "font_name": run.font.name if run.font.name else None,
                "font_size": run.font.size.pt if run.font.size else None,
                "font_color": self._get_font_color(run)
            }
            para_data["runs"].append(run_data)
        
        return para_data
    
    def _parse_table(self, table, index: int) -> Dict[str, Any]:
        """
        Parse a table with all formatting information.
        
        Args:
            table: docx table object
            index: Table index in document
            
        Returns:
            Dictionary with table data and formatting
        """
        table_data = {
            "index": index,
            "rows": [],
            "columns": len(table.columns),
            "style": table.style.name if table.style else None
        }
        
        for row_idx, row in enumerate(table.rows):
            row_data = {
                "index": row_idx,
                "cells": []
            }
            
            for cell_idx, cell in enumerate(row.cells):
                cell_data = {
                    "index": cell_idx,
                    "text": cell.text,
                    "paragraphs": []
                }
                
                # Parse paragraphs within the cell
                for para in cell.paragraphs:
                    if para.text.strip():
                        para_data = self._parse_paragraph(para, len(cell_data["paragraphs"]))
                        cell_data["paragraphs"].append(para_data)
                
                row_data["cells"].append(cell_data)
            
            table_data["rows"].append(row_data)
        
        return table_data
    
    def _parse_header_footer(self, header_footer, type_name: str) -> Dict[str, Any]:
        """
        Parse header or footer content.
        
        Args:
            header_footer: docx header/footer object
            type_name: "header" or "footer"
            
        Returns:
            Dictionary with header/footer data
        """
        data = {
            "type": type_name,
            "paragraphs": []
        }
        
        for i, paragraph in enumerate(header_footer.paragraphs):
            if paragraph.text.strip():
                para_data = self._parse_paragraph(paragraph, i)
                data["paragraphs"].append(para_data)
        
        return data
    
    def _extract_metadata(self, doc: Document) -> Dict[str, Any]:
        """Extract document metadata."""
        return {
            "title": doc.core_properties.title or "Untitled",
            "author": doc.core_properties.author or "Unknown",
            "created": str(doc.core_properties.created) if doc.core_properties.created else None,
            "modified": str(doc.core_properties.modified) if doc.core_properties.modified else None,
            "subject": doc.core_properties.subject or "",
            "keywords": doc.core_properties.keywords or ""
        }
    
    def _get_alignment(self, paragraph) -> str:
        """Get paragraph alignment."""
        alignment_map = {
            WD_ALIGN_PARAGRAPH.LEFT: "left",
            WD_ALIGN_PARAGRAPH.CENTER: "center",
            WD_ALIGN_PARAGRAPH.RIGHT: "right",
            WD_ALIGN_PARAGRAPH.JUSTIFY: "justify"
        }
        return alignment_map.get(paragraph.alignment, "left")
    
    def _is_heading(self, paragraph) -> bool:
        """Check if paragraph is a heading."""
        return paragraph.style.name.startswith('Heading') if paragraph.style else False
    
    def _get_heading_level(self, paragraph) -> int:
        """Get heading level (1-6)."""
        if not self._is_heading(paragraph):
            return 0
        
        try:
            return int(paragraph.style.name.split()[-1])
        except (ValueError, IndexError):
            return 1
    
    def _has_footnote(self, paragraph) -> bool:
        """Check if paragraph contains footnote references."""
        return bool(re.search(r'\[\d+\]', paragraph.text))
    
    def _extract_footnote_refs(self, paragraph) -> List[str]:
        """Extract footnote reference numbers from paragraph."""
        return re.findall(r'\[(\d+)\]', paragraph.text)
    
    def _get_font_color(self, run) -> Optional[str]:
        """Get font color as hex string."""
        if run.font.color and run.font.color.rgb:
            return str(run.font.color.rgb)
        return None
    
    def create_document(self, document_data: Dict[str, Any], output_path: str):
        """
        Create a new DOCX document from parsed data with preserved formatting.
        
        Args:
            document_data: Parsed document data
            output_path: Path for the output document
        """
        try:
            doc = Document()
            
            # Set document metadata
            if document_data.get("metadata"):
                self._set_metadata(doc, document_data["metadata"])
            
            # Add paragraphs
            for para_data in document_data.get("paragraphs", []):
                self._add_paragraph(doc, para_data)
            
            # Add tables
            for table_data in document_data.get("tables", []):
                self._add_table(doc, table_data)
            
            # Save document
            doc.save(output_path)
            self.logger.info(f"Document saved successfully: {output_path}")
            
        except Exception as e:
            self.logger.error(f"Error creating document {output_path}: {str(e)}")
            raise
    
    def _set_metadata(self, doc: Document, metadata: Dict[str, Any]):
        """Set document metadata."""
        if metadata.get("title"):
            doc.core_properties.title = metadata["title"]
        if metadata.get("author"):
            doc.core_properties.author = metadata["author"]
        if metadata.get("subject"):
            doc.core_properties.subject = metadata["subject"]
        if metadata.get("keywords"):
            doc.core_properties.keywords = metadata["keywords"]
    
    def _add_paragraph(self, doc: Document, para_data: Dict[str, Any]):
        """Add a paragraph with preserved formatting."""
        paragraph = doc.add_paragraph()
        
        # Set paragraph style
        if para_data.get("style") and para_data["style"] != "Normal":
            try:
                paragraph.style = para_data["style"]
            except:
                pass  # Style not found, use default
        
        # Set alignment
        alignment_map = {
            "left": WD_ALIGN_PARAGRAPH.LEFT,
            "center": WD_ALIGN_PARAGRAPH.CENTER,
            "right": WD_ALIGN_PARAGRAPH.RIGHT,
            "justify": WD_ALIGN_PARAGRAPH.JUSTIFY
        }
        if para_data.get("alignment") in alignment_map:
            paragraph.alignment = alignment_map[para_data["alignment"]]
        
        # Add runs with formatting
        if para_data.get("runs"):
            for run_data in para_data["runs"]:
                run = paragraph.add_run(run_data["text"])
                
                # Apply formatting
                if run_data.get("bold"):
                    run.bold = True
                if run_data.get("italic"):
                    run.italic = True
                if run_data.get("underline"):
                    run.underline = True
                if run_data.get("font_name"):
                    run.font.name = run_data["font_name"]
                if run_data.get("font_size"):
                    run.font.size = run_data["font_size"]
        else:
            # Fallback: add text without runs
            paragraph.text = para_data.get("text", "")
    
    def _add_table(self, doc: Document, table_data: Dict[str, Any]):
        """Add a table with preserved formatting."""
        if not table_data.get("rows"):
            return
        
        # Create table
        num_cols = table_data.get("columns", 1)
        num_rows = len(table_data["rows"])
        table = doc.add_table(rows=num_rows, cols=num_cols)
        
        # Apply table style if available
        if table_data.get("style"):
            try:
                table.style = table_data["style"]
            except:
                pass  # Style not found, use default
        
        # Fill table content
        for row_idx, row_data in enumerate(table_data["rows"]):
            for cell_idx, cell_data in enumerate(row_data["cells"]):
                if cell_idx < len(table.rows[row_idx].cells):
                    cell = table.rows[row_idx].cells[cell_idx]
                    
                    # Add paragraphs to cell
                    if cell_data.get("paragraphs"):
                        for para_data in cell_data["paragraphs"]:
                            self._add_paragraph_to_cell(cell, para_data)
                    else:
                        # Fallback: add text directly
                        cell.text = cell_data.get("text", "")
    
    def _add_paragraph_to_cell(self, cell, para_data: Dict[str, Any]):
        """Add a paragraph to a table cell with formatting."""
        paragraph = cell.add_paragraph()
        
        # Set paragraph style
        if para_data.get("style") and para_data["style"] != "Normal":
            try:
                paragraph.style = para_data["style"]
            except:
                pass
        
        # Set alignment
        alignment_map = {
            "left": WD_ALIGN_PARAGRAPH.LEFT,
            "center": WD_ALIGN_PARAGRAPH.CENTER,
            "right": WD_ALIGN_PARAGRAPH.RIGHT,
            "justify": WD_ALIGN_PARAGRAPH.JUSTIFY
        }
        if para_data.get("alignment") in alignment_map:
            paragraph.alignment = alignment_map[para_data["alignment"]]
        
        # Add runs with formatting
        if para_data.get("runs"):
            for run_data in para_data["runs"]:
                run = paragraph.add_run(run_data["text"])
                
                # Apply formatting
                if run_data.get("bold"):
                    run.bold = True
                if run_data.get("italic"):
                    run.italic = True
                if run_data.get("underline"):
                    run.underline = True
                if run_data.get("font_name"):
                    run.font.name = run_data["font_name"]
                if run_data.get("font_size"):
                    run.font.size = run_data["font_size"]
        else:
            # Fallback: add text without runs
            paragraph.text = para_data.get("text", "")
    
    def extract_text_for_translation(self, document_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Extract text segments that need translation while preserving structure.
        
        Args:
            document_data: Parsed document data
            
        Returns:
            List of text segments with metadata for translation
        """
        text_segments = []
        
        # Extract paragraph text
        for para in document_data.get("paragraphs", []):
            if para["text"].strip():
                text_segments.append({
                    "type": "paragraph",
                    "index": para["index"],
                    "text": para["text"],
                    "is_heading": para.get("is_heading", False),
                    "heading_level": para.get("heading_level", 0),
                    "style": para.get("style", "Normal")
                })
        
        # Extract table text
        for table in document_data.get("tables", []):
            for row in table.get("rows", []):
                for cell in row.get("cells", []):
                    if cell["text"].strip():
                        text_segments.append({
                            "type": "table_cell",
                            "table_index": table["index"],
                            "row_index": row["index"],
                            "cell_index": cell["index"],
                            "text": cell["text"]
                        })
        
        return text_segments
    
    def update_document_with_translations(self, document_data: Dict[str, Any], translations: List[Dict[str, Any]]):
        """
        Update document data with translated text.
        
        Args:
            document_data: Original document data
            translations: List of translated text segments
        """
        # Create a mapping for quick lookup
        translation_map = {}
        for translation in translations:
            key = f"{translation['type']}_{translation.get('index', 0)}"
            translation_map[key] = translation["translated_text"]
        
        # Update paragraph text
        for para in document_data.get("paragraphs", []):
            key = f"paragraph_{para['index']}"
            if key in translation_map:
                para["text"] = translation_map[key]
        
        # Update table text
        for table in document_data.get("tables", []):
            for row in table.get("rows", []):
                for cell in row.get("cells", []):
                    key = f"table_cell_{table['index']}_{row['index']}_{cell['index']}"
                    if key in translation_map:
                        cell["text"] = translation_map[key]
