"""
CrewAI Flow for Academic Document Translation with Formatting Preservation.
Orchestrates: IdentificationAgent -> BreakdownAgent -> TranslatorAgent -> FormattingAgent
"""

from crewai import Flow, Task, Crew, Process
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from typing import Dict, Any, List, Optional
import logging
import time
import json
from pathlib import Path

from agents.identification_agent import IdentificationAgent
from agents.breakdown_agent import BreakdownAgent
from agents.translator_agent import AcademicTranslatorAgent
from agents.formatting_agent import FormattingAgent
from utils.doc_parser import DocumentParser
from utils.logger import TranslationLogger
from utils.token_counter import TokenCounter


class TranslationFlow:
    """CrewAI Flow for orchestrating the complete translation pipeline."""
    
    def __init__(
        self,
        api_key: str,
        model_name: str = "gpt-3.5-turbo",
        provider: str = "openai",
        target_language: str = "Hindi",
        max_tokens_per_batch: int = 3000,
        retry_attempts: int = 3,
        retry_delay: float = 1.0
    ):
        """
        Initialize the translation flow.
        
        Args:
            api_key: API key for the LLM provider
            model_name: Model name to use
            provider: Provider name ("openai" or "groq")
            target_language: Target language for translation
            max_tokens_per_batch: Maximum tokens per batch
            retry_attempts: Number of retry attempts for failed operations
            retry_delay: Delay between retry attempts in seconds
        """
        self.api_key = api_key
        self.model_name = model_name
        self.provider = provider.lower()
        self.target_language = target_language
        self.max_tokens_per_batch = max_tokens_per_batch
        self.retry_attempts = retry_attempts
        self.retry_delay = retry_delay
        
        # Initialize components
        self.llm = self._initialize_llm()
        self.logger = TranslationLogger()
        self.doc_parser = DocumentParser()
        self.token_counter = TokenCounter(model_name)
        
        # Initialize agents
        self.identification_agent = IdentificationAgent(self.llm, target_language)
        self.breakdown_agent = BreakdownAgent(self.llm, target_language, max_tokens_per_batch)
        self.translator_agent = AcademicTranslatorAgent(
            api_key, model_name, provider, target_language, max_tokens_per_batch
        )
        self.formatting_agent = FormattingAgent(self.llm, target_language)
        
        # Setup logging
        self.logger_instance = logging.getLogger(__name__)
        
        # Flow state
        self.current_session_id = None
        self.flow_state = {
            "document_data": None,
            "analysis": None,
            "batches": [],
            "translated_batches": [],
            "formatted_document": None
        }
    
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
    
    def run(self, input_doc: str, target_lang: str = None) -> Dict[str, Any]:
        """
        Run the complete translation flow.
        
        Args:
            input_doc: Path to input document
            target_lang: Target language (overrides initialization)
            
        Returns:
            Dictionary with translation results and metadata
        """
        start_time = time.time()
        
        # Update target language if provided
        if target_lang:
            self.target_language = target_lang
            self.identification_agent.target_language = target_lang
            self.breakdown_agent.target_language = target_lang
            self.formatting_agent.target_language = target_lang
        
        try:
            # Initialize session
            self.current_session_id = self.logger.session_id
            self.logger.log_session_start(input_doc, self.target_language, self.model_name)
            
            # Step 1: Parse document

            self.logger.log_progress("Step 1: Parsing document structure")
            document_data = self._parse_document_with_retry(input_doc)
            self.flow_state["document_data"] = document_data
            
            # Step 2: Identify document structure and requirements
            self.logger.log_progress("Step 2: Analyzing document structure")
            analysis = self._identify_document_with_retry(document_data)
            self.flow_state["analysis"] = analysis
            
            # Step 3: Break down document into batches
            self.logger.log_progress("Step 3: Breaking down document into batches")
            batches = self._breakdown_document_with_retry(document_data, analysis)
            self.flow_state["batches"] = batches
            
            # Step 4: Translate batches
            self.logger.log_progress("Step 4: Translating document batches")
            translated_batches = self._translate_batches_with_retry(batches)
            self.flow_state["translated_batches"] = translated_batches
            
            # Step 5: Format and reconstruct document
            self.logger.log_progress("Step 5: Formatting and reconstructing document")
            formatted_document = self._format_document_with_retry(translated_batches, document_data)
            self.flow_state["formatted_document"] = formatted_document
            
            # Generate output
            output_path = self._generate_output_document(formatted_document, input_doc)
            
            # Calculate final metrics
            total_time = time.time() - start_time
            total_tokens = sum(batch.get("actual_tokens_used", 0) for batch in translated_batches)
            total_cost = sum(batch.get("actual_cost", 0) for batch in translated_batches)
            
            # Log completion
            self.logger.log_session_complete(output_path, total_time, total_tokens, total_cost)
            
            # Generate results
            results = {
                "success": True,
                "output_path": output_path,
                "session_id": self.current_session_id,
                "total_time": total_time,
                "total_tokens": total_tokens,
                "total_cost": total_cost,
                "batches_processed": len(translated_batches),
                "document_analysis": analysis,
                "flow_state": self.flow_state
            }
            
            self.logger.log_progress(f"Translation completed successfully in {total_time:.2f}s")
            
            return results
            
        except Exception as e:
            self.logger.log_error("flow_error", str(e))
            self.logger.log_progress(f"Translation failed: {str(e)}")
            
            return {
                "success": False,
                "error": str(e),
                "session_id": self.current_session_id,
                "flow_state": self.flow_state
            }
    
    def _parse_document_with_retry(self, input_doc: str) -> Dict[str, Any]:
        """Parse document with retry logic."""
        for attempt in range(self.retry_attempts):
            try:
                return self.doc_parser.parse_document(input_doc)
            except Exception as e:
                if attempt == self.retry_attempts - 1:
                    raise e
                self.logger.log_error("parsing_error", f"Attempt {attempt + 1} failed: {str(e)}")
                time.sleep(self.retry_delay)
    
    def _identify_document_with_retry(self, document_data: Dict[str, Any]) -> Dict[str, Any]:
        """Identify document structure with retry logic."""
        for attempt in range(self.retry_attempts):
            try:
                return self.identification_agent.analyze_document(document_data)
            except Exception as e:
                if attempt == self.retry_attempts - 1:
                    raise e
                self.logger.log_error("identification_error", f"Attempt {attempt + 1} failed: {str(e)}")
                
                time.sleep(self.retry_delay)
    
    def _breakdown_document_with_retry(self, document_data: Dict[str, Any], 
                                     analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Break down document with retry logic."""
        for attempt in range(self.retry_attempts):
            try:
                batches = self.breakdown_agent.break_down_document(document_data, analysis)
                # Optimize batches
                optimized_batches = self.breakdown_agent.optimize_batches(batches, analysis)
                return optimized_batches
            except Exception as e:
                if attempt == self.retry_attempts - 1:
                    raise e
                self.logger.log_error("breakdown_error", f"Attempt {attempt + 1} failed: {str(e)}")
                time.sleep(self.retry_delay)
    
    def _translate_batches_with_retry(self, batches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Translate batches with retry logic."""
        translated_batches = []
        
        for batch in batches:
            batch_start_time = time.time()
            
            # Log batch start
            self.logger.log_batch_start(
                batch["batch_number"],
                len(batches),
                batch["token_count"],
                batch["estimated_cost"]
            )
            
            # Translate with retry
            translated_batch = self._translate_single_batch_with_retry(batch)
            translated_batches.append(translated_batch)
            
            # Log batch completion
            batch_time = time.time() - batch_start_time
            actual_tokens = translated_batch.get("actual_tokens_used", batch["token_count"])
            actual_cost = translated_batch.get("actual_cost", batch["estimated_cost"])
            
            self.logger.log_batch_complete(
                batch["batch_number"],
                batch_time,
                actual_tokens,
                actual_cost
            )
        
        return translated_batches
    
    def _translate_single_batch_with_retry(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Translate a single batch with retry logic."""
        for attempt in range(self.retry_attempts):
            try:
                # Use the translator agent to translate the batch
                translated_segments = self.translator_agent._translate_batch(batch)
                
                # Add metadata
                batch["translated_segments"] = translated_segments
                batch["actual_tokens_used"] = self.token_counter.count_tokens(
                    " ".join(seg.get("translated_text", "") for seg in translated_segments)
                )
                batch["actual_cost"] = self.token_counter.estimate_cost(batch["actual_tokens_used"])
                batch["translation_success"] = True
                
                return batch
                
            except Exception as e:
                if attempt == self.retry_attempts - 1:
                    # Final attempt failed, return batch with error
                    batch["translation_success"] = False
                    batch["error"] = str(e)
                    batch["actual_tokens_used"] = 0
                    batch["actual_cost"] = 0
                    return batch
                
                self.logger.log_error("translation_error", 
                                    f"Batch {batch['batch_number']} attempt {attempt + 1} failed: {str(e)}")
                time.sleep(self.retry_delay)
    
    def _format_document_with_retry(self, translated_batches: List[Dict[str, Any]], 
                                  original_document: Dict[str, Any]) -> Dict[str, Any]:
        """Format document with retry logic."""
        for attempt in range(self.retry_attempts):
            try:
                return self.formatting_agent.format_translated_content(
                    translated_batches, original_document
                )
            except Exception as e:
                if attempt == self.retry_attempts - 1:
                    raise e
                self.logger.log_error("formatting_error", f"Attempt {attempt + 1} failed: {str(e)}")
                time.sleep(self.retry_delay)
    
    def _generate_output_document(self, formatted_document: Dict[str, Any], input_doc: str) -> str:
        """Generate the final output document."""
        # Create output directory
        output_dir = Path("output")
        output_dir.mkdir(exist_ok=True)
        
        # Generate output filename
        input_path = Path(input_doc)
        language_code = self.target_language.lower()[:2]
        output_filename = f"{input_path.stem}_translated_{language_code}{input_path.suffix}"
        output_path = output_dir / output_filename
        
        # Create the document
        self.doc_parser.create_document(formatted_document, str(output_path))
        
        return str(output_path)
    
    def get_flow_status(self) -> Dict[str, Any]:
        """Get current flow status and metrics."""
        return {
            "session_id": self.current_session_id,
            "target_language": self.target_language,
            "model_name": self.model_name,
            "provider": self.provider,
            "flow_state": self.flow_state,
            "retry_attempts": self.retry_attempts,
            "max_tokens_per_batch": self.max_tokens_per_batch
        }
    
    def save_flow_state(self, filepath: str = None):
        """Save current flow state to file."""
        if not filepath:
            filepath = f"logs/flow_state_{self.current_session_id}.json"
        
        flow_data = {
            "session_id": self.current_session_id,
            "timestamp": time.time(),
            "flow_state": self.flow_state,
            "configuration": {
                "target_language": self.target_language,
                "model_name": self.model_name,
                "provider": self.provider,
                "max_tokens_per_batch": self.max_tokens_per_batch,
                "retry_attempts": self.retry_attempts
            }
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(flow_data, f, indent=2, ensure_ascii=False)
        
        self.logger.log_progress(f"Flow state saved to: {filepath}")
    
    def load_flow_state(self, filepath: str):
        """Load flow state from file."""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                flow_data = json.load(f)
            
            self.flow_state = flow_data.get("flow_state", {})
            self.current_session_id = flow_data.get("session_id")
            
            self.logger.log_progress(f"Flow state loaded from: {filepath}")
            
        except Exception as e:
            self.logger.log_error("load_state_error", str(e))
            raise e
