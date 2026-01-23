# openai_utils.py (Ollama ONLY)

import requests
import numpy as np
import time
from typing import Optional, List, Dict, Any
from functools import wraps
import logging

# Configuration
OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_GENERATE_URL = f"{OLLAMA_BASE_URL}/api/generate"
OLLAMA_EMBEDDING_URL = f"{OLLAMA_BASE_URL}/api/embeddings"
OLLAMA_TAGS_URL = f"{OLLAMA_BASE_URL}/api/tags"
LLM_MODEL = "llama3:8b"
EMBEDDING_MODEL = "nomic-embed-text"  # Better for embeddings than llama3
REQUEST_TIMEOUT = 120
MAX_RETRIES = 3
RETRY_DELAY = 2

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def retry_on_failure(max_retries=MAX_RETRIES, delay=RETRY_DELAY):
    """Decorator for retrying failed API calls."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            current_delay = delay
            
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except requests.exceptions.ConnectionError as e:
                    last_exception = e
                    if attempt < max_retries - 1:
                        logger.warning(f"Connection error on attempt {attempt + 1}/{max_retries}: {e}")
                        logger.info(f"Retrying in {current_delay} seconds...")
                        time.sleep(current_delay)
                        current_delay *= 2  # Exponential backoff
                    else:
                        logger.error(f"Failed after {max_retries} attempts: {e}")
                except requests.exceptions.Timeout as e:
                    last_exception = e
                    if attempt < max_retries - 1:
                        logger.warning(f"Timeout on attempt {attempt + 1}/{max_retries}")
                        logger.info(f"Retrying in {current_delay} seconds...")
                        time.sleep(current_delay)
                        current_delay *= 2
                    else:
                        logger.error(f"Timeout after {max_retries} attempts: {e}")
                except Exception as e:
                    last_exception = e
                    logger.error(f"Unexpected error on attempt {attempt + 1}: {e}")
                    break  # Don't retry on unexpected errors
            
            if last_exception:
                raise last_exception
            return None
        return wrapper
    return decorator


def check_ollama_health() -> Dict[str, Any]:
    """
    Check if Ollama is running and models are available.
    Returns health status and available models.
    """
    try:
        response = requests.get(OLLAMA_TAGS_URL, timeout=10)
        response.raise_for_status()
        
        models_data = response.json()
        available_models = [model["name"] for model in models_data.get("models", [])]
        
        # Check if our required models are available
        llm_available = LLM_MODEL in available_models
        embedding_available = EMBEDDING_MODEL in available_models
        
        health_status = {
            "server_available": True,
            "llm_model_available": llm_available,
            "embedding_model_available": embedding_available,
            "available_models": available_models,
            "recommended_llm": LLM_MODEL,
            "recommended_embedding": EMBEDDING_MODEL
        }
        
        # Log warnings for missing models
        if not llm_available:
            logger.warning(f"LLM model '{LLM_MODEL}' not found. Available: {available_models}")
            if available_models:
                health_status["recommended_llm"] = available_models[0]
                logger.info(f"Using '{available_models[0]}' as fallback LLM model")
        
        if not embedding_available:
            logger.warning(f"Embedding model '{EMBEDDING_MODEL}' not found.")
            # Try to find any embedding model
            embedding_models = [m for m in available_models if "embed" in m.lower() or "bge" in m.lower()]
            if embedding_models:
                health_status["recommended_embedding"] = embedding_models[0]
                logger.info(f"Using '{embedding_models[0]}' as fallback embedding model")
            else:
                logger.warning("No embedding models found. Using LLM for embeddings (may be suboptimal).")
                health_status["recommended_embedding"] = health_status["recommended_llm"]
        
        return health_status
        
    except requests.exceptions.ConnectionError:
        logger.error("Cannot connect to Ollama. Make sure Ollama is running.")
        return {
            "server_available": False,
            "llm_model_available": False,
            "embedding_model_available": False,
            "available_models": [],
            "error": "Ollama server not reachable"
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {
            "server_available": False,
            "llm_model_available": False,
            "embedding_model_available": False,
            "available_models": [],
            "error": str(e)
        }


@retry_on_failure()
def generate_completion(
    prompt: str,
    model: str = LLM_MODEL,
    max_tokens: int = 1024,
    temperature: float = 0.5,
    system_prompt: Optional[str] = None,
    top_p: float = 0.9,
    top_k: int = 40
) -> Optional[str]:
    """
    Generate text completion using Ollama.
    
    Args:
        prompt: The user prompt
        model: Ollama model to use
        max_tokens: Maximum tokens to generate
        temperature: Creativity (0.0 to 1.0)
        system_prompt: Optional system prompt
        top_p: Nucleus sampling parameter
        top_k: Top-k sampling parameter
    
    Returns:
        Generated text or None if failed
    """
    
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
            "top_p": top_p,
            "top_k": top_k
        }
    }
    
    # Add system prompt if provided
    if system_prompt:
        payload["system"] = system_prompt
    
    try:
        logger.debug(f"Generating completion with model: {model}, max_tokens: {max_tokens}")
        res = requests.post(
            OLLAMA_GENERATE_URL,
            json=payload,
            timeout=REQUEST_TIMEOUT
        )
        res.raise_for_status()
        
        response_data = res.json()
        result = response_data.get("response", "").strip()
        
        # Log token usage if available
        if "eval_count" in response_data:
            eval_count = response_data.get("eval_count", 0)
            prompt_eval_count = response_data.get("prompt_eval_count", 0)
            logger.debug(f"Token usage - Prompt: {prompt_eval_count}, Generation: {eval_count}")
        
        return result
        
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 404:
            logger.error(f"Model '{model}' not found. Check available models with: ollama list")
        else:
            logger.error(f"HTTP error: {e}")
        return None
    except Exception as e:
        logger.error(f"Error generating completion: {e}")
        return None


@retry_on_failure()
def get_embedding(
    text: str,
    model: str = EMBEDDING_MODEL,
    normalize: bool = True
) -> Optional[np.ndarray]:
    """
    Get embedding vector for text using Ollama.
    
    Args:
        text: Text to embed
        model: Embedding model to use
        normalize: Whether to normalize the vector (recommended)
    
    Returns:
        Numpy array with embedding or None if failed
    """
    
    if not text or not text.strip():
        logger.warning("Empty text provided for embedding")
        return None
    
    payload = {
        "model": model,
        "prompt": text.strip()
    }
    
    try:
        logger.debug(f"Getting embedding with model: {model}, text length: {len(text)}")
        res = requests.post(
            OLLAMA_EMBEDDING_URL,
            json=payload,
            timeout=REQUEST_TIMEOUT
        )
        res.raise_for_status()
        
        response_data = res.json()
        embedding_list = response_data.get("embedding", [])
        
        if not embedding_list:
            logger.warning(f"No embedding returned from model '{model}'")
            return None
        
        embedding = np.array(embedding_list, dtype=np.float32)
        
        # Normalize the embedding (recommended for similarity search)
        if normalize and len(embedding) > 0:
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm
        
        logger.debug(f"Embedding generated - dimensions: {embedding.shape}")
        return embedding
        
    except requests.exceptions.HTTPError as e:
        if e.response.status_code == 404:
            logger.error(f"Embedding model '{model}' not found. Trying fallback to LLM model...")
            # Try using the LLM model as fallback (some LLMs support embeddings)
            return get_embedding(text, model=LLM_MODEL, normalize=normalize)
        else:
            logger.error(f"HTTP error getting embedding: {e}")
        return None
    except Exception as e:
        logger.error(f"Error getting embedding: {e}")
        return None


@retry_on_failure(max_retries=1)  # Only retry once for batch operations
def get_batch_embeddings(
    texts: List[str],
    model: str = EMBEDDING_MODEL,
    batch_size: int = 10,
    normalize: bool = True
) -> List[Optional[np.ndarray]]:
    """
    Get embeddings for multiple texts in batches.
    
    Args:
        texts: List of texts to embed
        model: Embedding model to use
        batch_size: Number of texts to process in each batch
        normalize: Whether to normalize vectors
    
    Returns:
        List of embeddings (some may be None if failed)
    """
    
    if not texts:
        return []
    
    embeddings = []
    total_batches = (len(texts) + batch_size - 1) // batch_size
    
    logger.info(f"Processing {len(texts)} texts in {total_batches} batches")
    
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        batch_num = i // batch_size + 1
        
        logger.info(f"Processing batch {batch_num}/{total_batches} ({len(batch)} texts)")
        
        for text in batch:
            embedding = get_embedding(text, model=model, normalize=normalize)
            embeddings.append(embedding)
        
        # Small delay between batches to avoid overwhelming the server
        if i + batch_size < len(texts):
            time.sleep(0.5)
    
    return embeddings


def get_available_models() -> List[str]:
    """
    Get list of available Ollama models.
    
    Returns:
        List of model names
    """
    try:
        response = requests.get(OLLAMA_TAGS_URL, timeout=10)
        response.raise_for_status()
        models_data = response.json()
        return [model["name"] for model in models_data.get("models", [])]
    except Exception as e:
        logger.error(f"Error getting available models: {e}")
        return []


def pull_model(model_name: str) -> bool:
    """
    Pull a model from Ollama library.
    
    Args:
        model_name: Name of model to pull
    
    Returns:
        True if successful, False otherwise
    """
    try:
        logger.info(f"Pulling model '{model_name}'...")
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/pull",
            json={"name": model_name},
            timeout=300  # Longer timeout for pulling models
        )
        response.raise_for_status()
        logger.info(f"Model '{model_name}' pulled successfully")
        return True
    except Exception as e:
        logger.error(f"Error pulling model '{model_name}': {e}")
        return False


# Initialize health check on import
_health_status = check_ollama_health()

if not _health_status["server_available"]:
    logger.error("""
    ⚠️  Ollama is not running or not accessible!
    
    To start Ollama:
    1. Install Ollama: https://ollama.ai/
    2. Start Ollama service
    3. Pull required models:
       - For LLM: ollama pull llama3:8b
       - For embeddings: ollama pull nomic-embed-text
    
    Then restart this application.
    """)
elif not _health_status["llm_model_available"]:
    # Update LLM_MODEL to available model
    available_models = _health_status["available_models"]
    if available_models:
        LLM_MODEL = available_models[0]
        logger.warning(f"Using '{LLM_MODEL}' as LLM model (original not found)")
    
if not _health_status["embedding_model_available"]:
    # Try to find any embedding model
    available_models = _health_status["available_models"]
    embedding_models = [m for m in available_models if "embed" in m.lower() or "bge" in m.lower()]
    if embedding_models:
        EMBEDDING_MODEL = embedding_models[0]
        logger.warning(f"Using '{EMBEDDING_MODEL}' as embedding model")
    else:
        # Fallback to using LLM for embeddings (not ideal but works)
        EMBEDDING_MODEL = LLM_MODEL
        logger.warning(f"No embedding model found. Using '{LLM_MODEL}' for embeddings (may be slow)")