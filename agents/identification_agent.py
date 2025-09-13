"""
Identification Agent for CrewAI Flow.
Analyzes the document structure and identifies translation requirements.
"""

from crewai import Agent
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from typing import Dict, Any, Optional
import logging


class IdentificationAgent:
    """Agent responsible for analyzing document structure and translation requirements."""
    
    def __init__(self, llm, target_language: str = "Hindi"):
        """
        Initialize the identification agent.
        
        Args:
            llm: Language model instance
            target_language: Target language for translation
        """
        self.llm = llm
        self.target_language = target_language
        self.logger = logging.getLogger(__name__)
        
        self.agent = self._create_agent()
    
    def _create_agent(self) -> Agent:
        """Create the identification agent."""
        return Agent(
            role="Document Structure Analyst",
            goal=f"Analyze academic documents to identify structure, content types, and translation requirements for {self.target_language} translation",
            backstory=f"""You are an expert document analyst specializing in academic papers and research documents. 
            Your expertise includes:
            - Identifying document structure (headings, sections, subsections)
            - Analyzing content types (text, tables, figures, citations)
            - Determining translation complexity and requirements
            - Assessing formatting preservation needs
            - Identifying academic terminology and domain-specific content
            
            You provide detailed analysis that helps optimize the translation process for {self.target_language} academic documents.""",
            verbose=True,
            allow_delegation=False,
            llm=self.llm,
            max_iter=2,
            max_execution_time=120
        )
    
    def analyze_document(self, document_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Analyze document structure and translation requirements.
        
        Args:
            document_data: Parsed document data
            
        Returns:
            Analysis results with structure and requirements
        """
        try:
            # Extract document information
            analysis = {
                "document_type": "academic_paper",
                "total_paragraphs": len(document_data.get("paragraphs", [])),
                "total_tables": len(document_data.get("tables", [])),
                "total_headers": len(document_data.get("headers", [])),
                "total_footers": len(document_data.get("footers", [])),
                "sections": [],
                "content_types": [],
                "translation_complexity": "medium",
                "formatting_requirements": [],
                "estimated_tokens": 0,
                "recommended_batch_size": 3000
            }
            
            # Analyze sections and headings
            sections = self._analyze_sections(document_data)
            analysis["sections"] = sections
            
            # Analyze content types
            content_types = self._analyze_content_types(document_data)
            analysis["content_types"] = content_types
            
            # Estimate translation complexity
            complexity = self._assess_complexity(document_data)
            analysis["translation_complexity"] = complexity
            
            # Identify formatting requirements
            formatting_reqs = self._identify_formatting_requirements(document_data)
            analysis["formatting_requirements"] = formatting_reqs
            
            # Estimate token count
            estimated_tokens = self._estimate_tokens(document_data)
            analysis["estimated_tokens"] = estimated_tokens
            
            # Recommend batch size based on complexity
            batch_size = self._recommend_batch_size(complexity, estimated_tokens)
            analysis["recommended_batch_size"] = batch_size
            
            self.logger.info(f"Document analysis completed: {analysis['total_paragraphs']} paragraphs, "
                           f"{analysis['total_tables']} tables, complexity: {complexity}")
            
            return analysis
            
        except Exception as e:
            self.logger.error(f"Error in document analysis: {str(e)}")
            # Return default analysis
            return {
                "document_type": "academic_paper",
                "total_paragraphs": len(document_data.get("paragraphs", [])),
                "total_tables": len(document_data.get("tables", [])),
                "sections": [],
                "content_types": ["text"],
                "translation_complexity": "medium",
                "formatting_requirements": ["preserve_formatting"],
                "estimated_tokens": 1000,
                "recommended_batch_size": 3000
            }
    
    def _analyze_sections(self, document_data: Dict[str, Any]) -> list:
        """Analyze document sections and headings."""
        sections = []
        
        for para in document_data.get("paragraphs", []):
            if para.get("is_heading", False):
                sections.append({
                    "level": para.get("heading_level", 1),
                    "text": para["text"],
                    "style": para.get("style", "Normal")
                })
        
        return sections
    
    def _analyze_content_types(self, document_data: Dict[str, Any]) -> list:
        """Analyze different content types in the document."""
        content_types = set()
        
        # Check for text content
        if document_data.get("paragraphs"):
            content_types.add("text")
        
        # Check for tables
        if document_data.get("tables"):
            content_types.add("tables")
        
        # Check for headers/footers
        if document_data.get("headers") or document_data.get("footers"):
            content_types.add("headers_footers")
        
        # Check for citations and references
        for para in document_data.get("paragraphs", []):
            if para.get("has_footnote", False):
                content_types.add("citations")
                break
        
        # Check for lists
        for para in document_data.get("paragraphs", []):
            if para.get("style", "").startswith("List"):
                content_types.add("lists")
                break
        
        return list(content_types)
    
    def _assess_complexity(self, document_data: Dict[str, Any]) -> str:
        """Assess translation complexity based on document content."""
        complexity_score = 0
        
        # Base complexity
        complexity_score += 1
        
        # Add complexity for tables
        if document_data.get("tables"):
            complexity_score += 2
        
        # Add complexity for technical content
        technical_keywords = ["algorithm", "methodology", "analysis", "experiment", "data", "model"]
        for para in document_data.get("paragraphs", []):
            text_lower = para["text"].lower()
            if any(keyword in text_lower for keyword in technical_keywords):
                complexity_score += 1
                break
        
        # Add complexity for citations
        for para in document_data.get("paragraphs", []):
            if para.get("has_footnote", False):
                complexity_score += 1
                break
        
        # Determine complexity level
        if complexity_score <= 2:
            return "low"
        elif complexity_score <= 4:
            return "medium"
        else:
            return "high"
    
    def _identify_formatting_requirements(self, document_data: Dict[str, Any]) -> list:
        """Identify formatting requirements for translation."""
        requirements = ["preserve_formatting"]
        
        # Check for headings
        has_headings = any(para.get("is_heading", False) for para in document_data.get("paragraphs", []))
        if has_headings:
            requirements.append("preserve_headings")
        
        # Check for tables
        if document_data.get("tables"):
            requirements.append("preserve_tables")
        
        # Check for text formatting
        has_formatting = False
        for para in document_data.get("paragraphs", []):
            for run in para.get("runs", []):
                if run.get("bold") or run.get("italic") or run.get("underline"):
                    has_formatting = True
                    break
            if has_formatting:
                break
        
        if has_formatting:
            requirements.append("preserve_text_formatting")
        
        # Check for citations
        has_citations = any(para.get("has_footnote", False) for para in document_data.get("paragraphs", []))
        if has_citations:
            requirements.append("preserve_citations")
        
        return requirements
    
    def _estimate_tokens(self, document_data: Dict[str, Any]) -> int:
        """Estimate total token count for the document."""
        total_tokens = 0
        
        # Count paragraph tokens (rough estimate)
        for para in document_data.get("paragraphs", []):
            # Rough estimate: 1 token per 4 characters
            total_tokens += len(para["text"]) // 4
        
        # Count table tokens
        for table in document_data.get("tables", []):
            for row in table.get("rows", []):
                for cell in row.get("cells", []):
                    total_tokens += len(cell["text"]) // 4
        
        return max(total_tokens, 100)  # Minimum 100 tokens
    
    def _recommend_batch_size(self, complexity: str, estimated_tokens: int) -> int:
        """Recommend batch size based on complexity and token count."""
        base_batch_size = 3000
        
        if complexity == "low":
            return min(base_batch_size, estimated_tokens // 2)
        elif complexity == "medium":
            return min(base_batch_size, estimated_tokens // 3)
        else:  # high
            return min(base_batch_size, estimated_tokens // 4)
