import os
import re
import sys
from typing import List
from openai import OpenAI

# Initialize OpenAI client (expects OPENAI_API_KEY in environment)
client = OpenAI()

# ANSI color codes for terminal output
WHITE = "\033[37m"
BRIGHT_WHITE = "\033[97m"
RESET = "\033[0m"

SYSTEM_PROMPT = (
    "You are an expert copy editor. "
    "Input will be Markdown/Quarto text. "
    "Correct grammar, spelling, and clarity while preserving meaning, "
    "markdown formatting, and inline code. "
    "Do not add explanations, just return the corrected paragraph text."
)

MODEL_NAME = "gpt-5-mini-2025-08-07"

def correct_paragraph(text: str, model: str = MODEL_NAME) -> str:
    """
    Send a single paragraph to the OpenAI API and return the corrected text.
    """
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
    )
    return resp.choices[0].message.content.strip()


def process_qmd_file(path: str, model: str = MODEL_NAME) -> None:
    """
    Given the path to a .qmd file:
      - finds each paragraph outside code blocks
      - sends it to OpenAI for correction
      - writes the corrected text back to the file
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")
    if not path.endswith(".qmd"):
        raise ValueError("File must have a .qmd extension")

    with open(path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    processed_lines: List[str] = []
    in_code_block = False
    paragraph_buffer: List[str] = []

    def flush_paragraph():
        nonlocal paragraph_buffer
        if not paragraph_buffer:
            return

        original_paragraph = "\n".join(paragraph_buffer)

        # Print original paragraph in white
        print(f"{WHITE}Original:{RESET}")
        print(f"{WHITE}{original_paragraph}{RESET}")
        print()

        # Call OpenAI to correct this paragraph
        try:
            corrected = correct_paragraph(original_paragraph, model=model)
        except Exception as e:
            # If something goes wrong, fall back to the original text
            print(f"Error correcting paragraph: {e}", file=sys.stderr)
            corrected = original_paragraph

        # Print corrected paragraph in bright white
        print(f"{BRIGHT_WHITE}Corrected:{RESET}")
        print(f"{BRIGHT_WHITE}{corrected}{RESET}")
        print("-" * 40)
        print()

        # Preserve paragraph as a block (multi-line) using line breaks from the corrected text
        processed_lines.extend(corrected.splitlines())
        paragraph_buffer = []

    for raw_line in lines:
        line = raw_line.rstrip("\n")

        # Detect start/end of fenced code block
        if line.strip().startswith("```"):
            # Finish any paragraph before toggling code state
            flush_paragraph()
            processed_lines.append(line)
            in_code_block = not in_code_block
            continue

        if in_code_block:
            # Code blocks are copied through verbatim
            processed_lines.append(line)
            continue

        # Outside code blocks: accumulate paragraphs separated by blank lines
        if line.strip() == "":
            # End of a paragraph
            flush_paragraph()
            processed_lines.append("")  # keep blank line as paragraph separator
        elif line.lstrip().startswith("#"):
            # Title/header lines are copied through verbatim
            flush_paragraph()
            processed_lines.append(line)
        elif line.lstrip().startswith("- "):
            # List items are copied through verbatim
            flush_paragraph()
            processed_lines.append(line)
        elif re.match(r"\d+\. ", line.lstrip()):
            # Numbered list items are copied through verbatim
            flush_paragraph()
            processed_lines.append(line)
        else:
            paragraph_buffer.append(line)

    # Flush any trailing paragraph at EOF
    flush_paragraph()

    # Write back to the same file
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(processed_lines) + "\n")

    print(f"Processed and updated: {path}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python correct_qmd.py path/to/file.qmd")
        sys.exit(1)

    filename = sys.argv[1]
    process_qmd_file(filename)
