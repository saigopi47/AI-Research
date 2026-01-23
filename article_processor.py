# article_processor.py
import os
import numpy as np
from typing import List, Optional, Dict, Any
import time

from utils import (
    ensure_dir_exists,
    slugify,
    save_text_and_embedding,
    load_text_and_embedding,
    split_into_sections,
    has_changed,
    clean_text_for_embedding,
    truncate_text
)
from config import *
from openai_utils import generate_completion, get_embedding, get_batch_embeddings
from vector_store import add_document  # For RAG


def process_article(paper_dir: str, title: str, force_regenerate: bool = False) -> Optional[Dict[str, Any]]:
    """
    Process an article: generate summaries, embeddings, and extract tags.
    
    Args:
        paper_dir: Directory name containing the article
        title: Article title
        force_regenerate: Force regeneration even if files exist
    
    Returns:
        Dictionary with processed article data, or None if failed
    """
    print(f"\n📄 Processing article: {title}")
    print(f"   Directory: {paper_dir}")
    
    paper_slug = slugify(title)
    paper_path = os.path.join(DOCS_DIR, paper_dir)
    ensure_dir_exists(paper_path)
    
    # Load or extract raw text
    extracted = load_text_and_embedding(paper_path, EXTRACTED_MD_FILE)
    if not extracted:
        print("❌ extracted.md missing")
        return None
    
    raw_text = extracted["content"]
    print(f"   Content length: {len(raw_text):,} characters")
    
    # Generate or update embeddings for raw text
    if force_regenerate or extracted["vector"] is None or has_changed(paper_path, EXTRACTED_MD_FILE, raw_text):
        print("   Generating embedding for raw content...")
        clean_text = clean_text_for_embedding(truncate_text(raw_text, 8000))  # Truncate for embedding
        raw_embedding = get_embedding(clean_text)
        if raw_embedding is not None:
            save_text_and_embedding(paper_path, EXTRACTED_MD_FILE, raw_text, raw_embedding)
            extracted["vector"] = raw_embedding
            print(f"   ✓ Embedding generated ({raw_embedding.shape})")
        else:
            print("   ⚠️ Could not generate embedding for raw content")
    else:
        print("   ✓ Using existing embedding for raw content")
    
    # Add to vector store for RAG
    if extracted["vector"] is not None:
        add_document(raw_text[:1000], {"type": "article", "title": title, "slug": paper_slug})
    
    # Article summary
    summary = None
    summary_file = os.path.join(paper_path, SUMMARIZED_MD_FILE)
    
    if not force_regenerate and os.path.exists(summary_file):
        print("   Loading existing summary...")
        with open(summary_file, "r", encoding="utf-8") as f:
            summary = f.read()
    else:
        print("   Generating article summary...")
        # Truncate text for summary generation (save tokens)
        summary_text = truncate_text(raw_text, 6000)
        
        # Try to get previous summary for context
        previous_summary = "N/A"
        if os.path.exists(summary_file):
            with open(summary_file, "r", encoding="utf-8") as f:
                previous_summary = f.read()
        
        summary = generate_completion(
            PROMPT_ARTICLE_SUMMARY.format(
                text=summary_text,
                previous_summary=previous_summary
            ),
            max_tokens=MAX_TOKENS_SUMMARY
        )
        
        if summary:
            # Generate embedding for summary
            summary_embedding = get_embedding(clean_text_for_embedding(summary))
            save_text_and_embedding(paper_path, SUMMARIZED_MD_FILE, summary, summary_embedding)
            print("   ✓ Summary generated")
            
            # Add summary to vector store
            add_document(summary, {"type": "summary", "title": title, "slug": paper_slug})
        else:
            print("   ❌ Failed to generate summary")
    
    # TLDR
    tldr = None
    tldr_file = os.path.join(paper_path, TLDR_MD_FILE)
    
    if not force_regenerate and os.path.exists(tldr_file):
        print("   Loading existing TLDR...")
        with open(tldr_file, "r", encoding="utf-8") as f:
            tldr = f.read()
    else:
        print("   Generating TLDR...")
        # Use summary if available, otherwise raw text
        tldr_source = summary or truncate_text(raw_text, 3000)
        
        tldr = generate_completion(
            PROMPT_TLDR_SUMMARY.format(text=tldr_source),
            max_tokens=MAX_TOKENS_TLDR
        )
        
        if tldr:
            # Generate embedding for TLDR
            tldr_embedding = get_embedding(clean_text_for_embedding(tldr))
            save_text_and_embedding(paper_path, TLDR_MD_FILE, tldr, tldr_embedding)
            print("   ✓ TLDR generated")
            
            # Add TLDR to vector store
            add_document(tldr, {"type": "tldr", "title": title, "slug": paper_slug})
        else:
            print("   ❌ Failed to generate TLDR")
    
    # Section summaries
    section_summaries = []
    sections_file = os.path.join(paper_path, SECTIONS_SUMMARIZED_MD_FILE)
    
    if not force_regenerate and os.path.exists(sections_file):
        print("   Loading existing section summaries...")
        with open(sections_file, "r", encoding="utf-8") as f:
            existing_sections = f.read()
            # Split by double newline (assuming that's how they're stored)
            section_summaries = [s.strip() for s in existing_sections.split("\n\n") if s.strip()]
    else:
        print("   Generating section summaries...")
        sections = split_into_sections(raw_text, SECTION_SEPARATOR, max_sections=20)
        print(f"   Found {len(sections)} sections")
        
        section_texts = []
        for i, sec in enumerate(sections, 1):
            if len(sec) > 10:  # Only process non-empty sections
                print(f"     Processing section {i}/{len(sections)}...")
                # Truncate long sections
                sec_truncated = truncate_text(sec, 2000)
                
                sec_sum = generate_completion(
                    PROMPT_SECTION_SUMMARY.format(text=sec_truncated),
                    max_tokens=200
                )
                
                if sec_sum:
                    section_summaries.append(sec_sum)
                    section_texts.append(sec_sum)
        
        if section_summaries:
            # Save concatenated section summaries
            all_sections_text = "\n\n".join(section_summaries)
            sections_embedding = get_embedding(clean_text_for_embedding(all_sections_text))
            save_text_and_embedding(
                paper_path,
                SECTIONS_SUMMARIZED_MD_FILE,
                all_sections_text,
                sections_embedding
            )
            print(f"   ✓ Generated {len(section_summaries)} section summaries")
            
            # Add section summaries to vector store
            for i, section_text in enumerate(section_texts):
                add_document(
                    section_text,
                    {"type": "section", "title": title, "slug": paper_slug, "section": i}
                )
        else:
            print("   ⚠️ No section summaries generated")
    
    # Tags
    tags = []
    tags_file = os.path.join(paper_path, "tags.json")
    
    if not force_regenerate and os.path.exists(tags_file):
        print("   Loading existing tags...")
        try:
            import json
            with open(tags_file, "r", encoding="utf-8") as f:
                tags = json.load(f)
        except:
            tags = []
    else:
        print("   Extracting tags...")
        # Use summary if available, otherwise raw text (truncated)
        tag_source = summary or truncate_text(raw_text, 4000)
        
        tags_raw = generate_completion(
            PROMPT_EXTRACT_TAGS.format(text=tag_source),
            max_tokens=100,
            temperature=0.3  # Lower temperature for more consistent tags
        )
        
        if tags_raw:
            # Parse tags
            raw_tags = [t.strip() for t in tags_raw.split(",") if t.strip()]
            tags = [slugify(t) for t in raw_tags]
            
            # Remove duplicates while preserving order
            seen = set()
            tags = [t for t in tags if not (t in seen or seen.add(t))]
            
            # Save tags
            try:
                import json
                with open(tags_file, "w", encoding="utf-8") as f:
                    json.dump(tags, f, indent=2)
                print(f"   ✓ Extracted {len(tags)} tags: {', '.join(tags[:5])}" + ("..." if len(tags) > 5 else ""))
            except Exception as e:
                print(f"   ⚠️ Could not save tags: {e}")
        else:
            print("   ❌ Failed to extract tags")
    
    # Create article metadata
    article_data = {
        "title": title,
        "paper_slug": paper_slug,
        "paper_dir": paper_dir,
        "content_path": os.path.join(paper_path, EXTRACTED_MD_FILE),
        "content": {
            "content": raw_text,
            "vector": extracted["vector"]
        },
        "summary": {
            "content": summary,
            "vector": load_text_and_embedding(paper_path, SUMMARIZED_MD_FILE)["vector"] if summary else None
        } if summary else None,
        "tldr": {
            "content": tldr,
            "vector": load_text_and_embedding(paper_path, TLDR_MD_FILE)["vector"] if tldr else None
        } if tldr else None,
        "section_summaries": [
            {
                "content": sec,
                "vector": None  # Individual section embeddings not stored
            }
            for sec in section_summaries
        ],
        "tags": tags,
        "processed_at": time.time()
    }
    
    # Save article metadata
    metadata_file = os.path.join(paper_path, "metadata.json")
    try:
        import json
        # Convert numpy arrays to lists for JSON serialization
        metadata_serializable = article_data.copy()
        if metadata_serializable["content"]["vector"] is not None:
            metadata_serializable["content"]["vector"] = metadata_serializable["content"]["vector"].tolist()
        if metadata_serializable["summary"] and metadata_serializable["summary"]["vector"] is not None:
            metadata_serializable["summary"]["vector"] = metadata_serializable["summary"]["vector"].tolist()
        if metadata_serializable["tldr"] and metadata_serializable["tldr"]["vector"] is not None:
            metadata_serializable["tldr"]["vector"] = metadata_serializable["tldr"]["vector"].tolist()
        
        with open(metadata_file, "w", encoding="utf-8") as f:
            json.dump(metadata_serializable, f, indent=2, default=str)
    except Exception as e:
        print(f"   ⚠️ Could not save metadata: {e}")
    
    print(f"   ✅ Article processing complete")
    return article_data


def batch_process_articles(paper_data: List[tuple], force_regenerate: bool = False) -> List[Dict[str, Any]]:
    """
    Process multiple articles.
    
    Args:
        paper_data: List of (paper_dir, title) tuples
        force_regenerate: Force regeneration even if files exist
    
    Returns:
        List of processed article data
    """
    processed_articles = []
    
    for paper_dir, title in paper_data:
        try:
            article = process_article(paper_dir, title, force_regenerate)
            if article:
                processed_articles.append(article)
        except Exception as e:
            print(f"❌ Error processing {title}: {e}")
            import traceback
            traceback.print_exc()
    
    return processed_articles