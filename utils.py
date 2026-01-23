# utils.py
import os
import re
import numpy as np
import hashlib
from typing import Optional, List, Dict, Any
import json

def ensure_dir_exists(path: str) -> str:
    """Ensure directory exists and return the path."""
    os.makedirs(path, exist_ok=True)
    return path

def slugify(text: str) -> str:
    """Convert text to URL-safe slug."""
    text = str(text).lower()
    text = re.sub(r'\s+', '-', text)
    text = re.sub(r'[^\w\-]', '', text)
    text = re.sub(r'\-+', '-', text)  # Remove multiple hyphens
    return text.strip('-') or "untitled"

def get_content_hash(text: str) -> str:
    """Generate MD5 hash for content to detect changes."""
    return hashlib.md5(text.encode('utf-8')).hexdigest()

def save_text_and_embedding(base_path: str, filename_md: str, text: str, vector: Optional[np.ndarray] = None):
    """
    Save text content and optional embedding vector.
    
    Args:
        base_path: Directory to save files in
        filename_md: Markdown filename (e.g., "extracted.md")
        text: Text content to save
        vector: Optional embedding vector
    """
    ensure_dir_exists(base_path)
    
    # Save text content
    md_path = os.path.join(base_path, filename_md)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(text)
    
    # Save content hash for change detection
    content_hash = get_content_hash(text)
    hash_path = os.path.join(base_path, f".{filename_md}.hash")
    with open(hash_path, "w", encoding="utf-8") as f:
        f.write(content_hash)
    
    # Save vector if provided
    if vector is not None:
        npz_path = os.path.join(base_path, filename_md.replace('.md', '.npz'))
        np.savez_compressed(npz_path, vector=vector)
        
        # Also save vector metadata
        meta_path = os.path.join(base_path, filename_md.replace('.md', '.meta.json'))
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({
                "hash": content_hash,
                "vector_shape": vector.shape,
                "vector_dtype": str(vector.dtype),
                "timestamp": os.path.getmtime(md_path) if os.path.exists(md_path) else None
            }, f, indent=2)

def load_text_and_embedding(base_path: str, filename_md: str) -> Optional[Dict[str, Any]]:
    """
    Load text content and embedding vector if they exist.
    
    Args:
        base_path: Directory containing files
        filename_md: Markdown filename to load
    
    Returns:
        Dictionary with 'content' and 'vector' keys, or None if file doesn't exist
    """
    md_path = os.path.join(base_path, filename_md)
    
    if not os.path.exists(md_path):
        return None
    
    # Load text content
    with open(md_path, "r", encoding="utf-8") as f:
        content = f.read()
    
    # Try to load vector
    vector = None
    npz_path = os.path.join(base_path, filename_md.replace('.md', '.npz'))
    if os.path.exists(npz_path):
        try:
            data = np.load(npz_path)
            vector = data['vector']
        except Exception as e:
            print(f"⚠️ Warning: Could not load vector from {npz_path}: {e}")
    
    return {
        "content": content,
        "vector": vector,
        "file_path": md_path,
        "hash": get_content_hash(content)
    }

def load_embedding_only(base_path: str, filename_md: str) -> Optional[np.ndarray]:
    """Load only the embedding vector, skipping text content."""
    npz_path = os.path.join(base_path, filename_md.replace('.md', '.npz'))
    
    if not os.path.exists(npz_path):
        return None
    
    try:
        data = np.load(npz_path)
        return data['vector']
    except Exception as e:
        print(f"⚠️ Error loading embedding from {npz_path}: {e}")
        return None

def has_changed(base_path: str, filename_md: str, text: str) -> bool:
    """
    Check if content has changed compared to saved version.
    
    Args:
        base_path: Directory containing the file
        filename_md: Markdown filename
        text: New text to compare
    
    Returns:
        True if content has changed, False if unchanged
    """
    # If file doesn't exist, it's considered "changed" (needs to be created)
    md_path = os.path.join(base_path, filename_md)
    if not os.path.exists(md_path):
        return True
    
    # Compare hashes
    new_hash = get_content_hash(text)
    
    hash_path = os.path.join(base_path, f".{filename_md}.hash")
    if os.path.exists(hash_path):
        with open(hash_path, "r", encoding="utf-8") as f:
            old_hash = f.read().strip()
        return new_hash != old_hash
    
    return True  # No hash file exists, assume changed

def split_into_sections(text: str, separator: str, max_sections: int = 50) -> List[str]:
    """
    Split text into sections using separator.
    
    Args:
        text: Text to split
        separator: Separator string
        max_sections: Maximum number of sections to return
    
    Returns:
        List of non-empty sections
    """
    sections = [s.strip() for s in text.split(separator) if s.strip()]
    return sections[:max_sections]

def truncate_text(text: str, max_chars: int = 10000, preserve_end: bool = False) -> str:
    """
    Truncate text to maximum length, optionally preserving the end.
    
    Args:
        text: Text to truncate
        max_chars: Maximum characters
        preserve_end: If True, keep the end of text; if False, keep the beginning
    
    Returns:
        Truncated text
    """
    if len(text) <= max_chars:
        return text
    
    if preserve_end:
        return "..." + text[-(max_chars - 3):]
    else:
        return text[:max_chars - 3] + "..."

def clean_text_for_embedding(text: str) -> str:
    """
    Clean text before generating embeddings.
    
    Args:
        text: Text to clean
    
    Returns:
        Cleaned text suitable for embedding
    """
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove markdown headers and code blocks (optional, depending on use case)
    text = re.sub(r'```[\s\S]*?```', '', text)  # Remove code blocks
    text = re.sub(r'#+\s*', '', text)  # Remove markdown headers
    
    # Trim and return
    return text.strip()