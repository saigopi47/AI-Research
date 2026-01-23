# config.py (FINAL – Ollama only, NO dotenv, NO OpenAI)

import os

# --- Paths ---
VAULT_DIR = "vault"
DOCS_DIR = os.path.join(VAULT_DIR, "docs")
TAGS_DIR = os.path.join(VAULT_DIR, "tags")

# --- Ollama config ---
OLLAMA_MODEL = "llama3:8b"

# Dummy placeholders (to satisfy imports elsewhere)
OPENAI_API_KEY = None
OPENAI_BASE_URL = None
GPT_MODEL_SUMMARIZE = OLLAMA_MODEL
GPT_MODEL_TAG = OLLAMA_MODEL
EMBEDDING_MODEL = None

# --- File Names ---
EXTRACTED_MD_FILE = "extracted.md"
SUMMARIZED_MD_FILE = "summarized.md"
SECTIONS_SUMMARIZED_MD_FILE = "sections_summarized.md"
TLDR_MD_FILE = "tldr.md"
TAG_DESCRIPTION_MD_FILE = "description.md"
TAG_SURVEY_MD_FILE = "survey.md"

# --- Prompts ---
PROMPT_ARTICLE_SUMMARY = """
Summarize the following article clearly and concisely.

Article:
{text}

Previous Summary:
{previous_summary}

Summary:
"""

PROMPT_SECTION_SUMMARY = """
Summarize this section.

{text}
"""

PROMPT_TLDR_SUMMARY = """
Give a 1–2 sentence TLDR.

{text}
"""

PROMPT_EXTRACT_TAGS = """
You are an information extraction system.

TASK:
Extract 5–8 concise, relevant keywords from the text.

RULES:
- Output ONLY a comma-separated list
- NO sentences
- NO explanations
- NO numbering
- Each tag: 1–3 words
- Lowercase only

TEXT:
{text}

TAGS:
"""


PROMPT_TAG_DESCRIPTION = """
Write a short explanation for the tag "{tag_name}".

Context:
{related_article_summaries}
"""

PROMPT_TAG_SURVEY = """
Create a short survey for "{tag_name}".

Articles:
{related_articles_info}
"""

# --- Other ---
SECTION_SEPARATOR = "<!-- SEPARATOR -->"
MAX_TOKENS_SUMMARY = 1024
MAX_TOKENS_TLDR = 150
MAX_TOKENS_TAG_DESCRIPTION = 500
MAX_TOKENS_TAG_SURVEY = 1500
