# main.py (Ollama-only)

import os
from typing import List, Tuple

from article_processor import process_article
from tag_manager import process_all_tags_iteratively
from models import ArticleSummary
from config import DOCS_DIR, VAULT_DIR, EXTRACTED_MD_FILE
from utils import ensure_dir_exists


def discover_papers() -> List[Tuple[str, str]]:
    """
    Discover papers inside vault/docs/.
    Each paper must be in its own folder and contain extracted.md
    """
    ensure_dir_exists(DOCS_DIR)

    papers: List[Tuple[str, str]] = []

    for item in os.listdir(DOCS_DIR):
        item_path = os.path.join(DOCS_DIR, item)

        if os.path.isdir(item_path):
            extracted_path = os.path.join(item_path, EXTRACTED_MD_FILE)

            if os.path.exists(extracted_path):
                # Convert folder name to readable title
                title = item.replace("_", " ").replace("-", " ").title()
                papers.append((item, title))
            else:
                print(f"Skipping {item}: extracted.md not found")

    return papers


def create_dummy_paper():
    """
    Create a dummy paper if none exist
    """
    dummy_dir = "example-paper-on-ai-ethics"
    dummy_title = "Example Paper on AI Ethics"

    dummy_path = os.path.join(DOCS_DIR, dummy_dir)
    ensure_dir_exists(dummy_path)

    extracted_md = os.path.join(dummy_path, EXTRACTED_MD_FILE)

    if not os.path.exists(extracted_md):
        with open(extracted_md, "w", encoding="utf-8") as f:
            f.write(
                f"# {dummy_title}\n\n"
                "This paper discusses ethical considerations in artificial intelligence.\n\n"
                "<!-- SEPARATOR -->\n\n"
                "Section 2 explores fairness, bias, and transparency.\n\n"
                "<!-- SEPARATOR -->\n\n"
                "Section 3 concludes with future research directions."
            )

        print(f"Created dummy paper at: {extracted_md}")

    return [(dummy_dir, dummy_title)]


def main():
    print("Starting RAG System Processing (Ollama)...\n")

    ensure_dir_exists(VAULT_DIR)
    ensure_dir_exists(DOCS_DIR)
    ensure_dir_exists(os.path.join(VAULT_DIR, "tags"))

    papers = discover_papers()

    if not papers:
        print("No papers found. Creating a dummy paper...\n")
        papers = create_dummy_paper()

    processed_articles: List[ArticleSummary] = []

    for paper_dir, paper_title in papers:
        print(f"Processing paper: {paper_title}")
        article = process_article(paper_dir, paper_title)

        if article:
            processed_articles.append(article)
        else:
            print(f"Failed to process: {paper_title}")

    if processed_articles:
        print("\nUpdating tags...\n")
        process_all_tags_iteratively(processed_articles)
    else:
        print("No articles processed. Skipping tag generation.")

    print("\nRAG System Processing Complete ✅")


if __name__ == "__main__":
    main()
