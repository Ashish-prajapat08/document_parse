# Academic Document Translation with Formatting Preservation

A professional-grade system for translating academic documents while preserving all formatting, structure, and academic tone. Built with CrewAI, OpenAI/Groq, and python-docx for production-ready translation workflows.

## 🌟 Features

- **Complete Formatting Preservation**: Maintains headings, bold/italic text, tables, citations, footnotes, and references
- **Smart Token Management**: Intelligent batching with token counting and cost estimation
- **Professional Logging**: Structured logs with batch tracking, token usage, and cost analysis
- **CrewAI Integration**: Multi-agent system with translator and quality reviewer agents
- **Multiple LLM Providers**: Support for OpenAI and Groq APIs
- **Academic Quality**: Specialized for scholarly documents with proper terminology handling
- **Production Ready**: Clean architecture, error handling, and comprehensive logging

## 🏗️ Architecture

```
project-root/
├── agents/
│   └── translator_agent.py      # CrewAI translator and quality reviewer agents
├── utils/
│   ├── doc_parser.py            # DOCX parsing with formatting preservation
│   ├── token_counter.py         # Token counting and cost estimation
│   └── logger.py                # Structured logging system
├── tests/
│   └── sample_docs/             # Sample documents for testing
├── logs/                        # Translation logs and session data
├── output/                      # Translated documents
├── main.py                      # CLI interface and orchestration
├── requirements.txt             # Python dependencies
└── README.md                    # This file
```

## 🚀 Quick Start

### 1. Installation

```bash
# Step 1: Virtual environment banao
python3 -m venv crewai_env

# Step 2: Activate karo
# Mac/Linux
source crewai_env/bin/activate
# Windows
crewai_env\Scripts\activate

# Step 3: Install dependencies
pip3 install -r requirements.txt
```

### 2. Environment Setup

Set your API key for your chosen provider:

```bash
# For OpenAI
export OPENAI_API_KEY="your-openai-api-key"

# For Groq
export GROQ_API_KEY="your-groq-api-key"
```

### 3. Basic Usage

```bash
# Translate a document to Hindi using OpenAI
python3 main.py document.docx --target-language Hindi --provider groq

# Translate to Spanish using Groq
python main.py paper.docx --target-language Spanish --provider groq

# Use a specific model
python main.py thesis.docx --target-language French --provider openai --model gpt-4
```

## 📖 Detailed Usage

### Command Line Options

```bash
python main.py <input_file> [options]

Required:
  input_file                 Path to the input DOCX file

Optional:
  --target-language TEXT     Target language (default: Hindi)
  --provider {openai,groq}   LLM provider (default: openai)
  --model TEXT              Model name (default: gpt-3.5-turbo)
  --output TEXT             Output file path (auto-generated if not provided)
  --max-tokens INTEGER      Maximum tokens per batch (default: 3000)
  --verbose                 Enable verbose output
  --help                    Show help message
```

### Examples

```bash
# Basic translation
python main.py research_paper.docx

# Custom language and provider
python main.py academic_paper.docx --target-language Spanish --provider groq

# High-quality translation with GPT-4
python main.py thesis.docx --target-language German --provider openai --model gpt-4

# Custom output file
python main.py document.docx --output my_translated_doc.docx

# Adjust batch size for large documents
python main.py large_document.docx --max-tokens 2000
```

## 🔧 Configuration

### Supported Languages

The system supports translation to any language supported by the underlying LLM. Common academic languages include:

- Hindi, Spanish, French, German, Chinese, Japanese, Arabic, Portuguese, Italian, Russian, and more.

### Model Recommendations

| Use Case            | Provider | Model           | Max Tokens | Cost     |
| ------------------- | -------- | --------------- | ---------- | -------- |
| General Translation | OpenAI   | gpt-3.5-turbo   | 4,096      | Low      |
| High Quality        | OpenAI   | gpt-4           | 8,192      | Medium   |
| Fast Processing     | Groq     | llama-3-8b-8192 | 8,192      | Very Low |
| Large Documents     | OpenAI   | gpt-4-turbo     | 128,000    | High     |

### Token Management

The system automatically handles token limits by:

- Splitting large documents into manageable batches
- Preserving context with overlapping text between batches
- Providing cost estimates before processing
- Logging actual token usage and costs

## 📊 Logging and Monitoring

### Log Files

All translation sessions are logged to:

- `logs/translation_log.json` - Detailed JSON logs
- `logs/session_YYYYMMDD_HHMMSS.json` - Individual session logs

### Log Information

Each log entry includes:

- Session ID and timestamps
- Batch processing details
- Token usage and cost estimates
- Processing times
- Error tracking
- Translation quality metrics

### Sample Log Entry

```json
{
  "session_id": "20241201_143022",
  "timestamp": "2024-12-01T14:30:22.123456",
  "event": "batch_complete",
  "batch_number": 3,
  "time_taken": 12.45,
  "actual_tokens_used": 2847,
  "actual_cost": 0.0042
}
```

## 🧪 Testing

### Sample Documents

Place test documents in `tests/sample_docs/` directory. The system works best with:

- Academic papers and research documents
- Theses and dissertations
- Technical reports
- Conference papers

### Test Commands

```bash
# Test with sample document
python main.py tests/sample_docs/sample_paper.docx --verbose

# Test different languages
python main.py tests/sample_docs/sample_paper.docx --target-language Spanish

# Test with different providers
python main.py tests/sample_docs/sample_paper.docx --provider groq
```

## 🔍 Technical Details

### Formatting Preservation

The system preserves:

- **Headings**: All heading levels (H1-H6) with proper hierarchy
- **Text Formatting**: Bold, italic, underline, font sizes, colors
- **Tables**: Complete table structure with cell formatting
- **Citations**: Footnote and reference formatting
- **Document Structure**: Paragraph alignment, spacing, indentation
- **Metadata**: Document properties, author, title, etc.

### Smart Batching Algorithm

1. **Text Analysis**: Analyzes document structure and content
2. **Token Counting**: Uses tiktoken for accurate token counting
3. **Intelligent Splitting**: Splits by paragraphs, preserving context
4. **Overlap Management**: Maintains context between batches
5. **Cost Optimization**: Balances batch size with processing efficiency

### Error Handling

- **Graceful Degradation**: Continues processing even if individual batches fail
- **Comprehensive Logging**: Tracks all errors with detailed context
- **Fallback Mechanisms**: Uses original text if translation fails
- **Recovery Options**: Supports resuming interrupted translations

## 🚀 Future Enhancements

### Planned Features

- **PDF Support**: Direct PDF translation with formatting preservation
- **Batch Processing**: Process multiple documents simultaneously
- **Translation Memory**: Reuse previous translations for consistency
- **Quality Scoring**: Automated translation quality assessment
- **Web Interface**: Browser-based translation interface
- **API Endpoints**: REST API for integration with other systems

### Extension Points

The modular architecture supports easy extension:

- Custom translation agents
- Additional LLM providers
- New document formats
- Specialized academic domains
- Quality assurance workflows

## 🤝 Contributing

This project leverages AI coding assistants (Cursor/Windsurf) for development. Contributions are welcome:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **CrewAI**: For the multi-agent framework
- **OpenAI/Groq**: For powerful language models
- **python-docx**: For document processing capabilities
- **AI Coding Assistants**: Cursor/Windsurf for development acceleration

## 📞 Support

For issues, questions, or contributions:

- Create an issue in the repository
- Check the logs for detailed error information
- Review the documentation for configuration options

---

**Built with ❤️ using AI coding assistants for rapid, professional development.**
