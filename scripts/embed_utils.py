"""Sentence embeddings for the embedding-similarity experiments, with an on-disk cache.

Needs `pip install sentence-transformers` (not in requirements.txt; only these experiments use it).
The default model, sentence-transformers/all-MiniLM-L6-v2, fits easily on a 4 GB GPU and also runs on CPU.
"""
import hashlib
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def encode(sentences, model_name=DEFAULT_MODEL, cache_dir="results/embeddings", batch_size=128):
    """Unit-length float32 embeddings, one row per sentence. Cached by model name + exact sentence list."""
    h = hashlib.sha1(model_name.encode("utf-8"))
    for s in sentences:
        h.update(s.encode("utf-8", "replace"))
        h.update(b"\x00")
    path = Path(cache_dir) / f"{model_name.replace('/', '_')}_{len(sentences)}_{h.hexdigest()[:12]}.npy"
    if path.exists():
        print(f"Embeddings: loaded {path}")
        return np.load(path)
    import torch
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(model_name, device=device)
    print(f"Embeddings: encoding {len(sentences)} sentences with {model_name} on {device}")
    E = model.encode(sentences, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True,
                     show_progress_bar=True).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, E)
    return E


def unit_rows(M):
    n = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.maximum(n, 1e-9)
