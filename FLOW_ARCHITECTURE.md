# CrewAI Flow Architecture

## Overview

The Academic Document Translation system now uses **CrewAI Flow** to orchestrate a sophisticated pipeline of specialized agents. This architecture provides better error handling, retry policies, and comprehensive logging.

## Flow Pipeline

```
Input Document → IdentificationAgent → BreakdownAgent → TranslatorAgent → FormattingAgent → Output Document
```

### 1. IdentificationAgent

**Role**: Document Structure Analyst

- Analyzes document structure and content types
- Identifies translation complexity and requirements
- Determines optimal batch sizes
- Assesses formatting preservation needs

**Key Functions**:

- `analyze_document()` - Complete document analysis
- `_analyze_sections()` - Extract heading hierarchy
- `_analyze_content_types()` - Identify text, tables, citations
- `_assess_complexity()` - Determine translation difficulty
- `_identify_formatting_requirements()` - List formatting needs

### 2. BreakdownAgent

**Role**: Document Breakdown Specialist

- Breaks down documents into optimal translation batches
- Preserves context and coherence across batches
- Manages token limits and cost optimization
- Ensures academic content integrity

**Key Functions**:

- `break_down_document()` - Create translation batches
- `_extract_text_segments()` - Extract all translatable content
- `_create_batches()` - Group segments by token limits
- `_format_batch_for_translation()` - Prepare batches for LLM
- `optimize_batches()` - Optimize based on complexity

### 3. TranslatorAgent

**Role**: Academic Document Translator

- Translates content while preserving academic tone
- Handles technical terminology accurately
- Maintains document structure and formatting markers
- Works with quality reviewer for refinement

**Key Functions**:

- `translate_document()` - Main translation orchestration
- `_translate_batch()` - Translate individual batches
- `_parse_translated_batch()` - Parse LLM responses
- `_update_document_with_translations()` - Apply translations

### 4. FormattingAgent

**Role**: Document Formatting Specialist

- Ensures proper formatting and structure preservation
- Validates and fixes formatting issues
- Applies language-specific formatting rules
- Maintains academic presentation standards

**Key Functions**:

- `format_translated_content()` - Main formatting orchestration
- `_apply_translations_to_document()` - Apply translations to document
- `_validate_and_fix_formatting()` - Ensure formatting integrity
- `ensure_consistency()` - Apply language-specific rules

## Flow Orchestration

### TranslationFlow Class

The main orchestrator that manages the entire pipeline:

```python
flow = TranslationFlow(
    api_key=api_key,
    model_name="gpt-3.5-turbo",
    provider="openai",
    target_language="Hindi",
    max_tokens_per_batch=3000,
    retry_attempts=3,
    retry_delay=1.0
)

results = flow.run(input_doc, target_language)
```

### Guardrails and Error Handling

1. **Retry Policy**: 3 attempts with 1-second delay for each operation
2. **Token Limits**: Configurable per batch with automatic splitting
3. **Comprehensive Logging**: All steps tracked with detailed metrics
4. **State Management**: Flow state saved and can be resumed
5. **Error Recovery**: Graceful degradation with fallback mechanisms

### Flow State Management

The flow maintains state throughout the process:

- `document_data`: Parsed document structure
- `analysis`: Document analysis results
- `batches`: Translation batches
- `translated_batches`: Translated content
- `formatted_document`: Final formatted document

## Usage

### Basic Usage

```bash
python main.py document.docx --target-language Hindi
```

### Advanced Usage

```bash
python main.py paper.docx \
  --target-language Spanish \
  --provider groq \
  --model llama-3-8b-8192 \
  --max-tokens 2000 \
  --verbose
```

### Flow Status and Monitoring

```python
# Get current flow status
status = flow.get_flow_status()

# Save flow state
flow.save_flow_state("backup_state.json")

# Load flow state
flow.load_flow_state("backup_state.json")
```

## Benefits of Flow Architecture

1. **Modularity**: Each agent has a specific responsibility
2. **Scalability**: Easy to add new agents or modify existing ones
3. **Reliability**: Comprehensive error handling and retry logic
4. **Observability**: Detailed logging and state tracking
5. **Flexibility**: Configurable parameters and guardrails
6. **Maintainability**: Clear separation of concerns

## Error Handling Strategy

1. **Retry Logic**: Automatic retry for transient failures
2. **Fallback Mechanisms**: Graceful degradation when possible
3. **State Preservation**: Save state for recovery
4. **Comprehensive Logging**: Track all errors and recovery attempts
5. **User Feedback**: Clear error messages and progress updates

## Performance Optimizations

1. **Smart Batching**: Optimal batch sizes based on complexity
2. **Token Management**: Accurate counting and cost estimation
3. **Parallel Processing**: Where possible, process batches in parallel
4. **Caching**: Reuse analysis results where appropriate
5. **Resource Management**: Efficient memory and API usage

This flow architecture provides a robust, scalable, and maintainable solution for academic document translation with comprehensive error handling and monitoring capabilities.
