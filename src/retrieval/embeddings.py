import os
from functools import lru_cache
from pathlib import Path
from tempfile import gettempdir


@lru_cache(maxsize=1)
def embedding_model():
    from fastembed import TextEmbedding

    cache = Path(gettempdir()) / "agentrag-embeddings" if os.getenv("VERCEL") else None
    return TextEmbedding("BAAI/bge-small-en-v1.5", cache_dir=str(cache) if cache else None)
