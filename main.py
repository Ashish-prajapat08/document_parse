#!/usr/bin/env python3
"""
Academic Document Translation with Formatting Preservation
Main entry point for the translation system.

This project leverages AI coding assistants (Cursor/Windsurf) for development
and uses CrewAI, OpenAI/Groq, and python-docx for professional-grade translation.
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Optional

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from flow import TranslationFlow


def setup_environment():
    """Setup environment and create necessary directories."""
    # Create logs directory
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    
    # Create output directory
    output_dir = Path("output")
    output_dir.mkdir(exist_ok=True)


def validate_input_file(file_path: str) -> bool:
    """
    Validate that the input file exists and is a DOCX file.
    
    Args:
        file_path: Path to the input file
        
    Returns:
        True if valid, False otherwise
    """
    if not os.path.exists(file_path):
        print(f"❌ Error: Input file '{file_path}' does not exist.")
        return False
    
    if not file_path.lower().endswith('.docx'):
        print(f"❌ Error: Input file must be a .docx file. Got: {file_path}")
        return False
    
    return True


def get_api_key(provider: str) -> Optional[str]:
    """
    Get API key from environment variables.
    
    Args:
        provider: Provider name ("openai" or "groq")
        
    Returns:
        API key if found, None otherwise
    """
    if provider.lower() == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("❌ Error: OPENAI_API_KEY environment variable not set.")
            print("Please set it with: export OPENAI_API_KEY='your-api-key'")
        return api_key
    elif provider.lower() == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            print("❌ Error: GROQ_API_KEY environment variable not set.")
            print("Please set it with: export GROQ_API_KEY='your-api-key'")
        return api_key
    else:
        print(f"❌ Error: Unsupported provider '{provider}'. Use 'openai' or 'groq'.")
        return None


def generate_output_filename(input_file: str, target_language: str) -> str:
    """
    Generate output filename based on input file and target language.
    
    Args:
        input_file: Path to input file
        target_language: Target language for translation
        
    Returns:
        Generated output filename
    """
    input_path = Path(input_file)
    language_code = target_language.lower()[:2]  # First 2 letters
    return f"{input_path.stem}_translated_{language_code}{input_path.suffix}"


def main():
    """Main function for the translation system."""
    parser = argparse.ArgumentParser(
        description="Academic Document Translation with Formatting Preservation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py document.docx --target-language Hindi --provider openai
  python main.py paper.docx --target-language Spanish --provider groq --model gpt-4
  python main.py thesis.docx --target-language French --output translated_thesis.docx

Environment Variables:
  OPENAI_API_KEY: Your OpenAI API key (for openai provider)
  GROQ_API_KEY: Your Groq API key (for groq provider)
        """
    )
    
    parser.add_argument(
        "input_file",
        help="Path to the input DOCX file to translate"
    )
    
    parser.add_argument(
        "--target-language",
        default="Hindi",
        help="Target language for translation (default: Hindi)"
    )
    
    parser.add_argument(
        "--provider",
        choices=["openai", "groq"],
        default="openai",
        help="LLM provider to use (default: openai)"
    )
    
    parser.add_argument(
        "--model",
        default="gpt-3.5-turbo",
        help="Model name to use (default: gpt-3.5-turbo)"
    )
    
    parser.add_argument(
        "--output",
        help="Output file path (auto-generated if not provided)"
    )
    
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=3000,
        help="Maximum tokens per batch (default: 3000)"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output"
    )
    
    args = parser.parse_args()
    
    print("control reached in here")

    # Setup environment
    setup_environment()
    
    
    # Validate input file
    if not validate_input_file(args.input_file):
        sys.exit(1)

        print("control 2")
    
    # Get API key
    api_key = get_api_key(args.provider)
    if not api_key:
        sys.exit(1)
    
    # Generate output filename if not provided
    if not args.output:
        args.output = generate_output_filename(args.input_file, args.target_language)
    
    # Ensure output is in output directory
    output_path = Path("output") / Path(args.output).name
    
    print("control 3\n")


    print("🚀 Academic Document Translation System")
    print("=" * 50)
    print(f"📄 Input file: {args.input_file}")
    print(f"🌐 Target language: {args.target_language}")
    print(f"🤖 Provider: {args.provider}")
    print(f"🧠 Model: {args.model}")
    print(f"📤 Output file: {output_path}")
    print(f"🔢 Max tokens per batch: {args.max_tokens}")
    print("=" * 50)
    
    try:
        # Initialize translation flow
        print("\n🔧 Initializing translation flow...")
        flow = TranslationFlow(
            api_key=api_key,
            model_name=args.model,
            provider=args.provider,
            target_language=args.target_language,
            max_tokens_per_batch=args.max_tokens,
            retry_attempts=3,
            retry_delay=1.0
        )
        
        print("control 44")
        # Run translation flow

        print("control 45")
        print(f"\n🌐 Starting translation flow to {args.target_language}...")
        print("control 69")


        start_time = time.time()
        
        results = flow.run(args.input_file, args.target_language)
        print("control 809000")
        total_time = time.time() - start_time
        
        if results["success"]:
            print("\n🎉 Translation completed successfully!")
            print("=" * 50)
            print(f"📄 Output file: {results['output_path']}")
            print(f"⏱️  Total time: {total_time:.2f}s")
            print(f"🔢 Total tokens: {results['total_tokens']:,}")
            print(f"💰 Total cost: ${results['total_cost']:.4f}")
            print(f"📦 Batches processed: {results['batches_processed']}")
            print(f"📋 Logs saved to: logs/")
            print("=" * 50)
            
            # Show document analysis
            analysis = results.get('document_analysis', {})
            if analysis:
                print(f"\n📊 Document Analysis:")
                print(f"   - Document type: {analysis.get('document_type', 'Unknown')}")
                print(f"   - Complexity: {analysis.get('translation_complexity', 'Unknown')}")
                print(f"   - Content types: {', '.join(analysis.get('content_types', []))}")
                print(f"   - Formatting requirements: {', '.join(analysis.get('formatting_requirements', []))}")
        else:
            print(f"\n❌ Translation failed: {results.get('error', 'Unknown error')}")
            if args.verbose:
                print(f"Flow state: {results.get('flow_state', {})}")
            sys.exit(1)
        
    except KeyboardInterrupt:
        print("\n\n⚠️  Translation interrupted by user.")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Error during translation: {str(e)}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
