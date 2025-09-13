"""
Token counting utility for managing LLM token limits and batching.
Uses tiktoken for accurate token counting across different models.
"""

import tiktoken
from typing import List, Dict, Tuple
import logging


class TokenCounter:
    """Handles token counting and text batching for LLM operations."""
    
    def __init__(self, model_name: str = "gpt-3.5-turbo"):
        """
        Initialize token counter for a specific model.
        
        Args:
            model_name: The OpenAI model name to use for token counting
        """
        self.model_name = model_name
        try:
            self.encoding = tiktoken.encoding_for_model(model_name)
        except KeyError:
            # Fallback to cl100k_base encoding for unknown models
            self.encoding = tiktoken.get_encoding("cl100k_base")
            logging.warning(f"Unknown model {model_name}, using cl100k_base encoding")
    
    def count_tokens(self, text: str) -> int:
        """
        Count tokens in the given text.
        
        Args:
            text: Input text to count tokens for
            
        Returns:
            Number of tokens in the text
        """
        if not text:
            return 0
        return len(self.encoding.encode(text))
    
    def estimate_cost(self, input_tokens: int, output_tokens: int = 0) -> float:
        """
        Estimate cost based on token usage.
        
        Args:
            input_tokens: Number of input tokens
            output_tokens: Number of output tokens
            
        Returns:
            Estimated cost in USD
        """
        # Pricing as of 2024 (adjust as needed)
        pricing = {
            "gpt-3.5-turbo": {"input": 0.0015, "output": 0.002},
            "gpt-4": {"input": 0.03, "output": 0.06},
            "gpt-4-turbo": {"input": 0.01, "output": 0.03}
        }
        
        model_pricing = pricing.get(self.model_name, pricing["gpt-3.5-turbo"])
        input_cost = (input_tokens / 1000) * model_pricing["input"]
        output_cost = (output_tokens / 1000) * model_pricing["output"]
        
        return input_cost + output_cost
    
    def split_text_into_batches(
        self, 
        text: str, 
        max_tokens: int = 3000,
        overlap_tokens: int = 100
    ) -> List[Dict[str, any]]:
        """
        Split text into batches that fit within token limits.
        
        Args:
            text: Text to split
            max_tokens: Maximum tokens per batch
            overlap_tokens: Number of tokens to overlap between batches
            
        Returns:
            List of batch dictionaries with text, token count, and batch info
        """
        if not text.strip():
            return []
        
        # Split by paragraphs first for better context preservation
        paragraphs = text.split('\n\n')
        batches = []
        current_batch = ""
        current_tokens = 0
        batch_number = 1
        
        for paragraph in paragraphs:
            paragraph_tokens = self.count_tokens(paragraph)
            
            # If single paragraph exceeds limit, split by sentences
            if paragraph_tokens > max_tokens:
                sentences = paragraph.split('. ')
                for sentence in sentences:
                    sentence_tokens = self.count_tokens(sentence)
                    
                    if current_tokens + sentence_tokens > max_tokens and current_batch:
                        # Save current batch
                        batches.append({
                            "batch_number": batch_number,
                            "text": current_batch.strip(),
                            "token_count": current_tokens,
                            "estimated_cost": self.estimate_cost(current_tokens)
                        })
                        
                        # Start new batch with overlap
                        overlap_text = self._get_overlap_text(current_batch, overlap_tokens)
                        current_batch = overlap_text + sentence
                        current_tokens = self.count_tokens(current_batch)
                        batch_number += 1
                    else:
                        current_batch += sentence + ". "
                        current_tokens += sentence_tokens
            else:
                # Check if adding this paragraph exceeds limit
                if current_tokens + paragraph_tokens > max_tokens and current_batch:
                    # Save current batch
                    batches.append({
                        "batch_number": batch_number,
                        "text": current_batch.strip(),
                        "token_count": current_tokens,
                        "estimated_cost": self.estimate_cost(current_tokens)
                    })
                    
                    # Start new batch with overlap
                    overlap_text = self._get_overlap_text(current_batch, overlap_tokens)
                    current_batch = overlap_text + paragraph
                    current_tokens = self.count_tokens(current_batch)
                    batch_number += 1
                else:
                    current_batch += paragraph + "\n\n"
                    current_tokens += paragraph_tokens
        
        # Add final batch if there's remaining content
        if current_batch.strip():
            batches.append({
                "batch_number": batch_number,
                "text": current_batch.strip(),
                "token_count": current_tokens,
                "estimated_cost": self.estimate_cost(current_tokens)
            })
        
        return batches
    
    def _get_overlap_text(self, text: str, overlap_tokens: int) -> str:
        """
        Get the last portion of text for overlap between batches.
        
        Args:
            text: Source text
            overlap_tokens: Number of tokens to include in overlap
            
        Returns:
            Overlap text
        """
        if not text or overlap_tokens <= 0:
            return ""
        
        tokens = self.encoding.encode(text)
        if len(tokens) <= overlap_tokens:
            return text
        
        # Get the last overlap_tokens tokens
        overlap_tokens_list = tokens[-overlap_tokens:]
        return self.encoding.decode(overlap_tokens_list)
    
    def get_model_info(self) -> Dict[str, any]:
        """
        Get information about the current model and encoding.
        
        Returns:
            Dictionary with model information
        """
        return {
            "model_name": self.model_name,
            "encoding_name": self.encoding.name,
            "max_tokens": self._get_model_max_tokens()
        }
    
    def _get_model_max_tokens(self) -> int:
        """Get maximum tokens for the current model."""
        max_tokens_map = {
            "gpt-3.5-turbo": 4096,
            "gpt-4": 8192,
            "gpt-4-turbo": 128000
        }
        return max_tokens_map.get(self.model_name, 4096)
