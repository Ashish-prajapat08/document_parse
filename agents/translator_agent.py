"""
CrewAI translator agent for academic document translation with formatting preservation.
Handles smart batching, token management, and maintains academic writing quality.
"""

from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from typing import List, Dict, Any, Optional
import logging
import time
import json
from utils.token_counter import TokenCounter
from utils.logger import TranslationLogger


class AcademicTranslatorAgent:
    """CrewAI-based translator agent for academic documents."""
    
    def __init__(
        self, 
        api_key: str,
        model_name: str = "gpt-3.5-turbo",
        provider: str = "openai",
        target_language: str = "Hindi",
        max_tokens_per_batch: int = 3000
    ):
        """
        Initialize the translator agent.
        
        Args:
            api_key: API key for the LLM provider
            model_name: Model name to use
            provider: Provider name ("openai" or "groq")
            target_language: Target language for translation
            max_tokens_per_batch: Maximum tokens per batch
        """
        self.api_key = api_key
        self.model_name = model_name
        self.provider = provider.lower()
        self.target_language = target_language
        self.max_tokens_per_batch = max_tokens_per_batch
        
        # Initialize components
        self.token_counter = TokenCounter(model_name)
        self.logger = TranslationLogger()
        
        # Initialize LLM
        self.llm = self._initialize_llm()
        
        # Create agents
        self.translator_agent = self._create_translator_agent()
        self.quality_reviewer = self._create_quality_reviewer()
        
        # Setup logging
        self.logger_instance = logging.getLogger(__name__)
    
    def _initialize_llm(self):
        """Initialize the LLM based on provider."""
        if self.provider == "openai":
            return ChatOpenAI(
                api_key=self.api_key,
                model_name=self.model_name,
                temperature=0.3,
                max_tokens=4000
            )
        elif self.provider == "groq":
            return ChatGroq(
                api_key=self.api_key,
                model_name=self.model_name,
                temperature=0.3,
                max_tokens=4000
            )
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")
    
    def _create_translator_agent(self) -> Agent:
        """Create the main translator agent."""
        return Agent(
            role="Academic Document Translator",
            goal=f"Translate academic documents from English to {self.target_language} while preserving all formatting, structure, and academic tone",
            backstory=f"""You are an expert academic translator specializing in translating scholarly documents from English to {self.target_language}. 
            You have extensive experience in:
            - Preserving academic writing style and terminology
            - Maintaining document structure (headings, tables, citations)
            - Translating technical terms accurately
            - Preserving formatting elements (bold, italic, footnotes)
            - Ensuring cultural and linguistic appropriateness for academic audiences
            
            Your translations are known for their accuracy, readability, and faithfulness to the original academic tone.""",
            verbose=True,
            allow_delegation=False,
            llm=self.llm,
            max_iter=3,
            max_execution_time=300
        )
    
    def _create_quality_reviewer(self) -> Agent:
        """Create the quality review agent."""
        return Agent(
            role="Academic Translation Quality Reviewer",
            goal=f"Review and refine translated text to ensure highest quality academic translation in {self.target_language}",
            backstory=f"""You are a senior academic editor and translation quality specialist with expertise in {self.target_language} academic writing.
            Your responsibilities include:
            - Reviewing translated text for accuracy and fluency
            - Ensuring academic terminology is correctly translated
            - Checking for consistency in translation choices
            - Verifying that formatting instructions are followed
            - Maintaining scholarly tone and register
            
            You have a keen eye for detail and ensure that every translation meets the highest academic standards.""",
            verbose=True,
            allow_delegation=False,
            llm=self.llm,
            max_iter=2,
            max_execution_time=180
        )
    
    def translate_document(self, document_data: Dict[str, Any], input_file: str) -> Dict[str, Any]:
        """
        Translate the entire document with smart batching.
        
        Args:
            document_data: Parsed document data
            input_file: Path to input file for logging
            
        Returns:
            Updated document data with translations
        """
        # Log session start
        self.logger.log_session_start(input_file, self.target_language, self.model_name)
        
        # Extract text segments for translation
        text_segments = self._extract_text_segments(document_data)
        
        if not text_segments:
            self.logger.log_progress("No text segments found for translation")
            return document_data
        
        # Create batches
        batches = self._create_translation_batches(text_segments)
        self.logger.log_progress(f"Created {len(batches)} batches for translation")
        
        # Translate each batch
        translated_segments = []
        total_tokens_used = 0
        total_cost = 0.0
        start_time = time.time()
        
        for batch in batches:
            batch_start_time = time.time()
            
            # Log batch start
            self.logger.log_batch_start(
                batch["batch_number"], 
                len(batches), 
                batch["token_count"], 
                batch["estimated_cost"]
            )
            
            try:
                # Translate batch
                batch_translations = self._translate_batch(batch)
                translated_segments.extend(batch_translations)
                
                # Calculate actual usage
                actual_tokens = self._calculate_actual_tokens(batch, batch_translations)
                actual_cost = self.token_counter.estimate_cost(actual_tokens)
                total_tokens_used += actual_tokens
                total_cost += actual_cost
                
                # Log batch completion
                batch_time = time.time() - batch_start_time
                self.logger.log_batch_complete(
                    batch["batch_number"], 
                    batch_time, 
                    actual_tokens, 
                    actual_cost
                )
                
            except Exception as e:
                self.logger.log_error("translation_error", str(e), batch["batch_number"])
                # Continue with next batch
                continue
        
        # Update document with translations
        self._update_document_with_translations(document_data, translated_segments)
        
        # Log session completion
        total_time = time.time() - start_time
        self.logger.log_session_complete(
            f"translated_{input_file}", 
            total_time, 
            total_tokens_used, 
            total_cost
        )
        
        return document_data
    
    def _extract_text_segments(self, document_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract text segments that need translation."""
        segments = []
        
        # Extract paragraph text
        for para in document_data.get("paragraphs", []):
            if para["text"].strip():
                segments.append({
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
                        segments.append({
                            "type": "table_cell",
                            "table_index": table["index"],
                            "row_index": row["index"],
                            "cell_index": cell["index"],
                            "text": cell["text"]
                        })
        
        return segments
    
    def _create_translation_batches(self, text_segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Create batches of text segments for translation."""
        batches = []
        current_batch = []
        current_tokens = 0
        batch_number = 1
        
        for segment in text_segments:
            segment_tokens = self.token_counter.count_tokens(segment["text"])
            
            # If single segment exceeds limit, handle it separately
            if segment_tokens > self.max_tokens_per_batch:
                if current_batch:
                    # Save current batch
                    batch_text = self._format_batch_for_translation(current_batch)
                    batches.append({
                        "batch_number": batch_number,
                        "segments": current_batch,
                        "text": batch_text,
                        "token_count": current_tokens,
                        "estimated_cost": self.token_counter.estimate_cost(current_tokens)
                    })
                    batch_number += 1
                    current_batch = []
                    current_tokens = 0
                
                # Handle oversized segment
                batches.append({
                    "batch_number": batch_number,
                    "segments": [segment],
                    "text": self._format_batch_for_translation([segment]),
                    "token_count": segment_tokens,
                    "estimated_cost": self.token_counter.estimate_cost(segment_tokens)
                })
                batch_number += 1
                continue
            
            # Check if adding this segment exceeds limit
            if current_tokens + segment_tokens > self.max_tokens_per_batch and current_batch:
                # Save current batch
                batch_text = self._format_batch_for_translation(current_batch)
                batches.append({
                    "batch_number": batch_number,
                    "segments": current_batch,
                    "text": batch_text,
                    "token_count": current_tokens,
                    "estimated_cost": self.token_counter.estimate_cost(current_tokens)
                })
                batch_number += 1
                current_batch = []
                current_tokens = 0
            
            current_batch.append(segment)
            current_tokens += segment_tokens
        
        # Add final batch
        if current_batch:
            batch_text = self._format_batch_for_translation(current_batch)
            batches.append({
                "batch_number": batch_number,
                "segments": current_batch,
                "text": batch_text,
                "token_count": current_tokens,
                "estimated_cost": self.token_counter.estimate_cost(current_tokens)
            })
        
        return batches
    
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
    
    def _translate_batch(self, batch: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Translate a single batch using CrewAI."""
        # Create translation task
        translation_task = Task(
            description=f"Translate the following academic text to {self.target_language}:\n\n{batch['text']}",
            agent=self.translator_agent,
            expected_output=f"Translated text in {self.target_language} with preserved formatting markers"
        )
        
        # Create quality review task
        review_task = Task(
            description=f"Review and refine the translated text to ensure highest quality academic translation in {self.target_language}",
            agent=self.quality_reviewer,
            expected_output="Refined and polished translated text ready for document integration"
        )
        
        # Create crew and execute
        crew = Crew(
            agents=[self.translator_agent, self.quality_reviewer],
            tasks=[translation_task, review_task],
            process=Process.sequential,
            verbose=True
        )
        
        try:
            result = crew.kickoff()
            translated_text = str(result)
            
            # Parse translated segments
            translated_segments = self._parse_translated_batch(translated_text, batch["segments"])
            return translated_segments
            
        except Exception as e:
            self.logger_instance.error(f"Error translating batch {batch['batch_number']}: {str(e)}")
            # Return original segments as fallback
            return [{"original": seg, "translated_text": seg["text"]} for seg in batch["segments"]]
    
    def _parse_translated_batch(self, translated_text: str, original_segments: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Parse translated batch text back into segments."""
        translated_segments = []
        
        # Split by formatting markers
        parts = translated_text.split('\n\n')
        
        for i, segment in enumerate(original_segments):
            if i < len(parts):
                # Extract text from the part (remove formatting markers)
                part_text = parts[i]
                if '[HEADING LEVEL' in part_text:
                    part_text = part_text.split(']: ', 1)[1] if ']: ' in part_text else part_text
                elif '[PARAGRAPH' in part_text:
                    part_text = part_text.split(']: ', 1)[1] if ']: ' in part_text else part_text
                elif '[TABLE CELL]' in part_text:
                    part_text = part_text.split(']: ', 1)[1] if ']: ' in part_text else part_text
                
                translated_segments.append({
                    "original": segment,
                    "translated_text": part_text.strip()
                })
            else:
                # Fallback: use original text
                translated_segments.append({
                    "original": segment,
                    "translated_text": segment["text"]
                })
        
        return translated_segments
    
    def _calculate_actual_tokens(self, batch: Dict[str, Any], translations: List[Dict[str, Any]]) -> int:
        """Calculate actual tokens used for a batch."""
        # Estimate based on input and output
        input_tokens = batch["token_count"]
        output_tokens = sum(
            self.token_counter.count_tokens(t["translated_text"]) 
            for t in translations
        )
        return input_tokens + output_tokens
    
    def _update_document_with_translations(self, document_data: Dict[str, Any], translated_segments: List[Dict[str, Any]]):
        """Update document data with translated text."""
        # Create mapping for quick lookup
        translation_map = {}
        for segment in translated_segments:
            original = segment["original"]
            if original["type"] == "paragraph":
                key = f"paragraph_{original['index']}"
            elif original["type"] == "table_cell":
                key = f"table_{original['table_index']}_row_{original['row_index']}_cell_{original['cell_index']}"
            else:
                continue
            
            translation_map[key] = segment["translated_text"]
        
        # Update paragraph text
        for para in document_data.get("paragraphs", []):
            key = f"paragraph_{para['index']}"
            if key in translation_map:
                para["text"] = translation_map[key]
        
        # Update table text
        for table in document_data.get("tables", []):
            for row in table.get("rows", []):
                for cell in row.get("cells", []):
                    key = f"table_{table['index']}_row_{row['index']}_cell_{cell['index']}"
                    if key in translation_map:
                        cell["text"] = translation_map[key]
