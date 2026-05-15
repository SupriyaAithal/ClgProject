"""
Context Cleaning Utilities for Evaluation

This module provides functions to clean context and LLM responses
from markdown table artifacts that negatively impact evaluation metrics.
"""

import re
from typing import List


def clean_table_markers(text: str) -> str:
    """
    Remove table markers and excessive markdown formatting from text.

    This improves evaluation metrics by removing noise that doesn't
    contribute to semantic meaning.

    Args:
        text: Text potentially containing TABLE_START/TABLE_END markers

    Returns:
        Cleaned text with markers removed
    """
    if not text:
        return text

    # Remove table boundary markers
    text = text.replace('TABLE_START', '')
    text = text.replace('TABLE_END', '')

    # Remove markdown header separators (e.g., | --- | --- |)
    text = re.sub(r'\|\s*-+\s*\|(?:\s*-+\s*\|)*', '', text)

    # Clean up excessive pipe symbols while preserving some table structure
    # Convert | cell1 | cell2 | to "cell1, cell2"
    text = re.sub(r'\|\s*([^|]+?)\s*\|', lambda m: m.group(1).strip() + ', ', text)

    # Remove remaining single pipes
    text = text.replace('|', '')

    # Clean up spacing around commas
    text = re.sub(r'\s*,\s*', ', ', text)

    # Remove trailing commas
    text = re.sub(r',\s*\.', '.', text)
    text = re.sub(r',\s*\n', '\n', text)

    # Normalize whitespace
    text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)  # Max 2 newlines
    text = re.sub(r' +', ' ', text)  # Normalize spaces

    return text.strip()


def clean_markdown_formatting(text: str) -> str:
    """
    Remove markdown bold/italic formatting that may appear in responses.

    Args:
        text: Text with potential markdown formatting

    Returns:
        Cleaned text without markdown formatting
    """
    if not text:
        return text

    # Remove bold formatting
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)

    # Remove italic formatting
    text = re.sub(r'\*(.*?)\*', r'\1', text)
    text = re.sub(r'_(.*?)_', r'\1', text)

    return text


def convert_table_to_natural_language(text: str) -> str:
    """
    Convert markdown table format to natural language.

    Example:
        INPUT: | Medicine | Dose | | Pantoprazol | 40 mg |
        OUTPUT: Medicine: Pantoprazol, Dose: 40 mg.

    Args:
        text: Text containing markdown tables

    Returns:
        Text with tables converted to natural language
    """
    if not text or '|' not in text:
        return text

    # Split text into lines
    lines = text.split('\n')
    result_lines = []

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        # Check if this looks like a table header
        if line.startswith('|') and '|' in line:
            # Try to find the table
            table_lines = []
            while i < len(lines) and '|' in lines[i]:
                table_lines.append(lines[i].strip())
                i += 1

            # Convert table to natural language
            if len(table_lines) >= 2:
                converted = _convert_single_table(table_lines)
                result_lines.append(converted)
            else:
                result_lines.extend(table_lines)
        else:
            result_lines.append(line)
            i += 1

    return '\n'.join(result_lines)


def _convert_single_table(table_lines: List[str]) -> str:
    """
    Convert a single markdown table to natural language.

    Args:
        table_lines: Lines of a markdown table

    Returns:
        Natural language representation
    """
    # Extract cells from each line
    rows = []
    for line in table_lines:
        # Skip separator lines
        if re.match(r'\|\s*-+\s*\|', line):
            continue

        # Extract cells
        cells = [cell.strip().replace('**', '') for cell in line.split('|') if cell.strip()]
        if cells:
            rows.append(cells)

    if len(rows) < 2:
        return '\n'.join(table_lines)

    # First row is headers
    headers = rows[0]
    data_rows = rows[1:]

    # Convert to natural language
    sentences = []
    for row in data_rows:
        # Pad row if needed
        while len(row) < len(headers):
            row.append('')

        # Create "Header: Value" pairs
        pairs = []
        for i, (header, value) in enumerate(zip(headers, row)):
            if value and value != '-':
                pairs.append(f"{header}: {value}")

        if pairs:
            sentences.append(', '.join(pairs) + '.')

    return ' '.join(sentences) if sentences else '\n'.join(table_lines)


def clean_context_for_evaluation(context: str) -> str:
    """
    Main function to clean context before passing to LLM during evaluation.

    This function applies all cleaning steps to improve evaluation quality.

    Args:
        context: Retrieved context that may contain table markers

    Returns:
        Cleaned context ready for LLM
    """
    # Step 1: Remove table markers
    context = clean_table_markers(context)

    # Step 2: Remove markdown formatting
    context = clean_markdown_formatting(context)

    # Step 3: Normalize whitespace
    context = re.sub(r'\n\s*\n\s*\n+', '\n\n', context)
    context = re.sub(r' +', ' ', context)

    return context.strip()


def clean_llm_response(response: str) -> str:
    """
    Clean LLM-generated response before calculating evaluation metrics.

    Args:
        response: LLM-generated answer

    Returns:
        Cleaned response
    """
    # Remove any table markers that might have been included
    response = clean_table_markers(response)

    # Remove markdown formatting
    response = clean_markdown_formatting(response)

    # Normalize whitespace
    response = re.sub(r'\s+', ' ', response)

    return response.strip()


def clean_contexts_list(contexts: List[str]) -> List[str]:
    """
    Clean a list of context strings.

    Args:
        contexts: List of context strings

    Returns:
        List of cleaned context strings
    """
    return [clean_context_for_evaluation(ctx) for ctx in contexts]


# Example usage and testing
if __name__ == "__main__":
    # Test case
    sample_text = """
    TABLE_START
    | **Medicine** | **Dose** | **Frequency** |
    | ------------ | -------- | ------------- |
    | Pantoprazol | 40 mg | 1-0-0 |
    | Valganciclovir | 450 mg | 2-0-0 |
    TABLE_END

    Some regular text here.
    """

    print("Original:")
    print(sample_text)
    print("\nCleaned:")
    print(clean_context_for_evaluation(sample_text))
    print("\n" + "="*60)

    # Test table conversion
    table_text = """| Medicine | Dose | | Pantoprazol | 40 mg |"""
    print("\nTable to NL:")
    print(convert_table_to_natural_language(table_text))
