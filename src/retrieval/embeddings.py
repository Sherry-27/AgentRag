import os
import re
import unicodedata
import zlib
from collections import Counter
from functools import lru_cache
from math import log
from pathlib import Path
from tempfile import gettempdir


WORKSPACE_EMBEDDING_METHOD = "hashed-text-v1"
_WORKSPACE_DIMENSIONS = 1024
_WORD = re.compile(r"[^\W_]+")
_STOP_WORDS = frozenset(
    "a an and are as at be by can could did do does for from had has have how i in is it its "
    "of on or should that the their them they this to was we were what when where which who why "
    "will with would you your".split()
)


@lru_cache(maxsize=1)
def embedding_model():
    from fastembed import TextEmbedding

    cache = Path(gettempdir()) / "agentrag-embeddings" if os.getenv("VERCEL") else None
    return TextEmbedding("BAAI/bge-small-en-v1.5", cache_dir=str(cache) if cache else None)


class WorkspaceEmbedding:
    """Map word and character features to local, normalized text vectors."""

    def embed(self, texts):
        return (self._vector(text) for text in texts)

    def query_embed(self, text):
        return self.embed((text,))

    @staticmethod
    def _vector(text):
        import numpy as np

        words = Counter(
            word for word in _WORD.findall(unicodedata.normalize("NFKC", text).casefold())
            if word not in _STOP_WORDS
        )
        vector = np.zeros(_WORKSPACE_DIMENSIONS, dtype=np.float32)
        for word, count in words.items():
            weight = 1 + log(count)
            _add_feature(vector, f"word:{word}", weight)
            bounded = f"^{word}$"
            grams = {bounded[index:index + 3] for index in range(len(bounded) - 2)}
            for gram in sorted(grams):
                _add_feature(vector, f"gram:{gram}", 0.6 * weight / len(grams) ** 0.5)
        norm = np.linalg.norm(vector)
        if norm:
            vector /= norm
        return vector


def _add_feature(vector, feature, weight):
    digest = zlib.crc32(feature.encode())
    bucket = digest % len(vector)
    vector[bucket] += weight if digest & (1 << 31) else -weight


def workspace_embedding_model():
    return WorkspaceEmbedding()
