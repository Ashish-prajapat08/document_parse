"""
Structured logging utility for the translation project.
Provides both console and JSON file logging with detailed metrics.
"""

import json
import logging
import os
from datetime import datetime
from typing import Dict, Any, Optional
from pathlib import Path


class TranslationLogger:
    """Handles structured logging for translation operations."""
    
    def __init__(self, log_dir: str = "logs"):
        """
        Initialize the logger.
        
        Args:
            log_dir: Directory to store log files
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        # Setup console logger
        self.console_logger = self._setup_console_logger()
        
        # Setup JSON file logger
        self.json_logger = self._setup_json_logger()
        
        # Session tracking
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_logs = []
    
    def _setup_console_logger(self) -> logging.Logger:
        """Setup console logger with colored output."""
        logger = logging.getLogger("translation_console")
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(levelname)s - %(message)s',
                datefmt='%H:%M:%S'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        
        return logger
    
    def _setup_json_logger(self) -> logging.Logger:
        """Setup JSON file logger."""
        logger = logging.getLogger("translation_json")
        logger.setLevel(logging.INFO)
        
        if not logger.handlers:
            log_file = self.log_dir / "translation_log.json"
            handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
            handler.setFormatter(logging.Formatter('%(message)s'))
            logger.addHandler(handler)
        
        return logger
    
    def log_session_start(self, input_file: str, target_language: str, model_name: str):
        """
        Log the start of a translation session.
        
        Args:
            input_file: Path to input document
            target_language: Target language for translation
            model_name: LLM model being used
        """
        session_info = {
            "session_id": self.session_id,
            "timestamp": datetime.now().isoformat(),
            "event": "session_start",
            "input_file": input_file,
            "target_language": target_language,
            "model_name": model_name
        }
        
        self._log_to_console(f"🚀 Starting translation session: {self.session_id}")
        self._log_to_console(f"📄 Input: {input_file}")
        self._log_to_console(f"🌐 Target language: {target_language}")
        self._log_to_console(f"🤖 Model: {model_name}")
        
        self._log_to_json(session_info)
        self.session_logs.append(session_info)
    
    def log_batch_start(self, batch_number: int, total_batches: int, token_count: int, estimated_cost: float):
        """
        Log the start of a batch translation.
        
        Args:
            batch_number: Current batch number
            total_batches: Total number of batches
            token_count: Number of tokens in this batch
            estimated_cost: Estimated cost for this batch
        """
        batch_info = {
            "session_id": self.session_id,
            "timestamp": datetime.now().isoformat(),
            "event": "batch_start",
            "batch_number": batch_number,
            "total_batches": total_batches,
            "token_count": token_count,
            "estimated_cost": estimated_cost
        }
        
        self._log_to_console(
            f"📦 Processing batch {batch_number}/{total_batches} "
            f"({token_count} tokens, ~${estimated_cost:.4f})"
        )
        
        self._log_to_json(batch_info)
        self.session_logs.append(batch_info)
    
    def log_batch_complete(self, batch_number: int, time_taken: float, actual_tokens_used: int, actual_cost: float):
        """
        Log the completion of a batch translation.
        
        Args:
            batch_number: Current batch number
            time_taken: Time taken in seconds
            actual_tokens_used: Actual tokens used
            actual_cost: Actual cost incurred
        """
        batch_info = {
            "session_id": self.session_id,
            "timestamp": datetime.now().isoformat(),
            "event": "batch_complete",
            "batch_number": batch_number,
            "time_taken": time_taken,
            "actual_tokens_used": actual_tokens_used,
            "actual_cost": actual_cost
        }
        
        self._log_to_console(
            f"✅ Batch {batch_number} completed in {time_taken:.2f}s "
            f"({actual_tokens_used} tokens, ${actual_cost:.4f})"
        )
        
        self._log_to_json(batch_info)
        self.session_logs.append(batch_info)
    
    def log_error(self, error_type: str, error_message: str, batch_number: Optional[int] = None):
        """
        Log an error that occurred during translation.
        
        Args:
            error_type: Type of error (e.g., 'api_error', 'parsing_error')
            error_message: Detailed error message
            batch_number: Batch number where error occurred (if applicable)
        """
        error_info = {
            "session_id": self.session_id,
            "timestamp": datetime.now().isoformat(),
            "event": "error",
            "error_type": error_type,
            "error_message": error_message,
            "batch_number": batch_number
        }
        
        self._log_to_console(f"❌ Error in batch {batch_number or 'N/A'}: {error_message}")
        
        self._log_to_json(error_info)
        self.session_logs.append(error_info)
    
    def log_session_complete(self, output_file: str, total_time: float, total_tokens: int, total_cost: float):
        """
        Log the completion of the entire translation session.
        
        Args:
            output_file: Path to output document
            total_time: Total time taken in seconds
            total_tokens: Total tokens used
            total_cost: Total cost incurred
        """
        session_info = {
            "session_id": self.session_id,
            "timestamp": datetime.now().isoformat(),
            "event": "session_complete",
            "output_file": output_file,
            "total_time": total_time,
            "total_tokens": total_tokens,
            "total_cost": total_cost
        }
        
        self._log_to_console(f"🎉 Translation completed!")
        self._log_to_console(f"📄 Output: {output_file}")
        self._log_to_console(f"⏱️  Total time: {total_time:.2f}s")
        self._log_to_console(f"🔢 Total tokens: {total_tokens:,}")
        self._log_to_console(f"💰 Total cost: ${total_cost:.4f}")
        
        self._log_to_json(session_info)
        self.session_logs.append(session_info)
    
    def log_progress(self, message: str, level: str = "info"):
        """
        Log a general progress message.
        
        Args:
            message: Message to log
            level: Log level (info, warning, error)
        """
        log_info = {
            "session_id": self.session_id,
            "timestamp": datetime.now().isoformat(),
            "event": "progress",
            "level": level,
            "message": message
        }
        
        if level == "error":
            self._log_to_console(f"❌ {message}")
        elif level == "warning":
            self._log_to_console(f"⚠️  {message}")
        else:
            self._log_to_console(f"ℹ️  {message}")
        
        self._log_to_json(log_info)
        self.session_logs.append(log_info)
    
    def _log_to_console(self, message: str):
        """Log message to console."""
        self.console_logger.info(message)
    
    def _log_to_json(self, log_entry: Dict[str, Any]):
        """Log structured data to JSON file."""
        self.json_logger.info(json.dumps(log_entry, ensure_ascii=False))
    
    def get_session_summary(self) -> Dict[str, Any]:
        """
        Get a summary of the current session.
        
        Returns:
            Dictionary with session summary
        """
        if not self.session_logs:
            return {}
        
        # Calculate totals
        total_tokens = sum(
            log.get("actual_tokens_used", 0) 
            for log in self.session_logs 
            if log.get("event") == "batch_complete"
        )
        
        total_cost = sum(
            log.get("actual_cost", 0) 
            for log in self.session_logs 
            if log.get("event") == "batch_complete"
        )
        
        batch_count = len([
            log for log in self.session_logs 
            if log.get("event") == "batch_complete"
        ])
        
        error_count = len([
            log for log in self.session_logs 
            if log.get("event") == "error"
        ])
        
        return {
            "session_id": self.session_id,
            "total_batches": batch_count,
            "total_tokens": total_tokens,
            "total_cost": total_cost,
            "error_count": error_count,
            "logs": self.session_logs
        }
    
    def save_session_log(self, filename: Optional[str] = None):
        """
        Save the complete session log to a separate file.
        
        Args:
            filename: Optional custom filename
        """
        if not filename:
            filename = f"session_{self.session_id}.json"
        
        log_file = self.log_dir / filename
        with open(log_file, 'w', encoding='utf-8') as f:
            json.dump(self.get_session_summary(), f, indent=2, ensure_ascii=False)
        
        self._log_to_console(f"💾 Session log saved: {log_file}")
