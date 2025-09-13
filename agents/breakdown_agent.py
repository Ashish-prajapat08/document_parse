"""
Breakdown Agent for CrewAI Flow.
Breaks down the document into manageable chunks for translation.
"""

from crewai import Agent
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from typing import Dict, Any, List, Optional
import logging
from utils.token_counter import TokenCounter


class BreakdownAgent:
    """Agent responsible for breaking down documents into translation batches."""
    
    def __init__(self, llm, target_language: str = "Hindi", max_tokens_per_batch: int = 3000):
        """
        Initialize the breakdown agent.
        
        Args:
            llm: Language model instance
            target_language: Target language for translation
            max_tokens_per_batch: Maximum tokens per batch
        """
        self.llm = llm
        self.target_language = target_language
        self.max_tokens_per_batch = max_tokens_per_batch
        self.token_counter = TokenCounter()
        self.logger = logging.getLogger(__name__)
        
        self.agent = self._create_agent()
    
    def _create_agent(self) -> Agent:
        """Create the breakdown agent."""
        return Agent(
            role="Document Breakdown Specialist",
            goal=f"Break down academic documents into optimal translation batches for {self.target_language} translation",
            backstory=f"""You are an expert in document processing and batch optimization for translation workflows. 
            Your expertise includes:
            - Analyzing document structure and content flow
            - Creating optimal batch sizes for translation efficiency
            - Preserving context and coherence across batches
            - Managing token limits and cost optimization
            - Ensuring academic content integrity during breakdown
            
            You create intelligent batch strategies that maximize translation quality while minimizing costs for {self.target_language} academic documents.""",
            verbose=True,
            allow_delegation=False,
            llm=self.llm,
            max_iter=2,
            max_execution_time=120
        )
    
    def break_down_document(self, document_data: Dict[str, Any], analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Break down document into translation batches.
        
        Args:
            document_data: Parsed document data
            analysis: Document analysis from identification agent
            
        Returns:
            List of batches ready for translation
        """
        try:
            # Extract text segments
            text_segments = self._extract_text_segments(document_data)
            
            if not text_segments:
                self.logger.warning("No text segments found for breakdown")
                return []
            
            # Create batches based on analysis
            batches = self._create_batches(text_segments, analysis)
            
            self.logger.info(f"Document broken down into {len(batches)} batches")
            
            return batches
            
        except Exception as e:
            self.logger.error(f"Error in document breakdown: {str(e)}")
            return []
    
    def _extract_text_segments(self, document_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract text segments that need translation."""
        segments = []
        
        # Extract paragraph segments
        for para in document_data.get("paragraphs", []):
            if para["text"].strip():
                segments.append({
                    "type": "paragraph",
                    "index": para["index"],
                    "text": para["text"],
                    "is_heading": para.get("is_heading", False),
                    "heading_level": para.get("heading_level", 0),
                    "style": para.get("style", "Normal"),
                    "runs": para.get("runs", [])
                })
        
        # Extract table segments
        for table in document_data.get("tables", []):
            for row in table.get("rows", []):
                for cell in row.get("cells", []):
                    if cell["text"].strip():
                        segments.append({
                            "type": "table_cell",
                            "table_index": table["index"],
                            "row_index": row["index"],
                            "cell_index": cell["index"],
                            "text": cell["text"],
                            "paragraphs": cell.get("paragraphs", [])
                        })
        
        return segments
    
    def _create_batches(self, segments: List[Dict[str, Any]], analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Create translation batches from segments."""
        batches = []
        current_batch = []
        current_tokens = 0
        batch_number = 1
        
        # Use recommended batch size from analysis
        max_tokens = analysis.get("recommended_batch_size", self.max_tokens_per_batch)
        
        for segment in segments:
            segment_tokens = self.token_counter.count_tokens(segment["text"])
            
            # If single segment exceeds limit, handle it separately
            if segment_tokens > max_tokens:
                if current_batch:
                    # Save current batch
                    batch = self._finalize_batch(current_batch, batch_number, current_tokens)
                    batches.append(batch)
                    batch_number += 1
                    current_batch = []
                    current_tokens = 0
                
                # Handle oversized segment
                batch = self._finalize_batch([segment], batch_number, segment_tokens)
                batches.append(batch)
                batch_number += 1
                continue
            
            # Check if adding this segment exceeds limit
            if current_tokens + segment_tokens > max_tokens and current_batch:
                # Save current batch
                batch = self._finalize_batch(current_batch, batch_number, current_tokens)
                batches.append(batch)
                batch_number += 1
                current_batch = []
                current_tokens = 0
            
            current_batch.append(segment)
            current_tokens += segment_tokens
        
        # Add final batch
        if current_batch:
            batch = self._finalize_batch(current_batch, batch_number, current_tokens)
            batches.append(batch)
        
        return batches
    
    def _finalize_batch(self, segments: List[Dict[str, Any]], batch_number: int, token_count: int) -> Dict[str, Any]:
        """Finalize a batch with metadata and formatting."""
        # Calculate estimated cost
        estimated_cost = self.token_counter.estimate_cost(token_count)
        
        # Format batch for translation
        formatted_text = self._format_batch_for_translation(segments)
        
        return {
            "batch_number": batch_number,
            "segments": segments,
            "text": formatted_text,
            "token_count": token_count,
            "estimated_cost": estimated_cost,
            "segment_count": len(segments),
            "has_headings": any(seg.get("is_heading", False) for seg in segments),
            "has_tables": any(seg.get("type") == "table_cell" for seg in segments)
        }
    
    def _format_batch_for_translation(self, segments: List[Dict[str, Any]]) -> str:
        """Format a batch of segments for translation."""
        formatted_text = f"Translate the following academic text to {self.target_language}:\n\n"
        
        for i, segment in enumerate(segments):
            if segment["type"] == "paragraph":
                if segment.get("is_heading"):
                    formatted_text += f"[HEADING LEVEL {segment.get('heading_level', 1)}]: {segment['text']}\n\n"
                else:
                    formatted_text += f"[PARAGRAPH {i+1}]: {segment['text']}\n\n"
            elif segment["type"] == "table_cell":
                formatted_text += f"[TABLE CELL]: {segment['text']}\n\n"
        
        formatted_text += f"\nInstructions:\n"
        formatted_text += f"- Preserve all formatting markers (HEADING LEVEL, PARAGRAPH, TABLE CELL)\n"
        formatted_text += f"- Maintain academic tone and terminology\n"
        formatted_text += f"- Translate technical terms accurately\n"
        formatted_text += f"- Keep the same structure and organization\n"
        formatted_text += f"- Return only the translated text with the same formatting markers\n"
        
        return formatted_text
    
    def optimize_batches(self, batches: List[Dict[str, Any]], analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Optimize batches based on analysis and requirements.
        
        Args:
            batches: List of batches to optimize
            analysis: Document analysis from identification agent
            
        Returns:
            Optimized batches
        """
        optimized_batches = []
        
        for batch in batches:
            # Apply optimization based on complexity
            complexity = analysis.get("translation_complexity", "medium")
            
            if complexity == "high":
                # For high complexity, reduce batch size
                if batch["token_count"] > 2000:
                    # Split large batches
                    sub_batches = self._split_large_batch(batch)
                    optimized_batches.extend(sub_batches)
                else:
                    optimized_batches.append(batch)
            else:
                # For low/medium complexity, keep as is
                optimized_batches.append(batch)
        
        return optimized_batches
    
    def _split_large_batch(self, batch: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Split a large batch into smaller ones."""
        segments = batch["segments"]
        if len(segments) <= 1:
            return [batch]
        
        # Split segments in half
        mid_point = len(segments) // 2
        first_half = segments[:mid_point]
        second_half = segments[mid_point:]
        
        # Create two new batches
        batch1 = self._finalize_batch(first_half, batch["batch_number"], 
                                    sum(self.token_counter.count_tokens(seg["text"]) for seg in first_half))
        batch2 = self._finalize_batch(second_half, batch["batch_number"] + 1, 
                                    sum(self.token_counter.count_tokens(seg["text"]) for seg in second_half))
        
        return [batch1, batch2]
