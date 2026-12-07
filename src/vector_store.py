"""Local, deterministic vector store and embedder compatible with Python 3.15+."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9]+")


@dataclass
class KnowledgeDocument:
    """A single indexed knowledge-base record."""

    page_content: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {"page_content": self.page_content, "metadata": self.metadata}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "KnowledgeDocument":
        return cls(
            page_content=str(data["page_content"]),
            metadata=dict(data.get("metadata", {})),
        )


class DeterministicHashEmbedder:
    """Stateless, deterministic L2-normalized word + char-ngram hash embedder.

    Stateless embedding ensures incremental updates are idempotent and cached
    embeddings for unchanged documents remain valid across versions.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def _hash_feature(self, feature: str) -> Tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        idx = val % self.dim
        sign = 1.0 if ((val >> 16) & 1) == 0 else -1.0
        return idx, sign

    def embed_text(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        if not text:
            return vec
        lowered = text.lower()
        tokens = TOKEN_RE.findall(lowered)
        if not tokens:
            return vec

        # Word unigrams (higher weight) and bigrams
        counts: Dict[str, float] = {}
        for tok in tokens:
            counts[f"w:{tok}"] = counts.get(f"w:{tok}", 0.0) + 1.0
        for i in range(len(tokens) - 1):
            bg = f"b:{tokens[i]}_{tokens[i + 1]}"
            counts[bg] = counts.get(bg, 0.0) + 0.8

        # Character 3-grams for morphological robustness (e.g., mac/macbook, powerbi)
        compact = " ".join(tokens)
        for i in range(max(0, len(compact) - 2)):
            cg = f"c:{compact[i : i + 3]}"
            counts[cg] = counts.get(cg, 0.0) + 0.25

        for feat, tf in counts.items():
            idx, sign = self._hash_feature(feat)
            weight = 1.0 + math.log(tf) if tf > 1.0 else tf
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def embed_documents(self, texts: Iterable[str]) -> np.ndarray:
        rows = [self.embed_text(t) for t in texts]
        if not rows:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack(rows)

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_text(text)


class LocalVectorIndex:
    """Safe, JSON + NumPy cosine-similarity vector index."""

    def __init__(
        self,
        documents: Optional[List[KnowledgeDocument]] = None,
        vectors: Optional[np.ndarray] = None,
        embedder: Optional[DeterministicHashEmbedder] = None,
    ) -> None:
        self.embedder = embedder or DeterministicHashEmbedder()
        self.documents: List[KnowledgeDocument] = list(documents or [])
        if vectors is not None:
            self.vectors = np.asarray(vectors, dtype=np.float32)
        elif self.documents:
            self.vectors = self.embedder.embed_documents(d.page_content for d in self.documents)
        else:
            self.vectors = np.zeros((0, self.embedder.dim), dtype=np.float32)

    @classmethod
    def from_documents(
        cls,
        documents: List[KnowledgeDocument],
        embedder: Optional[DeterministicHashEmbedder] = None,
        cached_vectors: Optional[Dict[str, List[float]]] = None,
    ) -> Tuple["LocalVectorIndex", int]:
        """Build an index, reusing cached embeddings where document content_hash matches.

        Returns (index, newly_embedded_count).
        """
        emb = embedder or DeterministicHashEmbedder()
        if not documents:
            return cls(documents=[], vectors=np.zeros((0, emb.dim), dtype=np.float32), embedder=emb), 0

        cache = cached_vectors or {}
        vecs: List[np.ndarray] = []
        newly_embedded = 0
        for doc in documents:
            doc_hash = doc.metadata.get("record_hash")
            if doc_hash and doc_hash in cache:
                vecs.append(np.asarray(cache[doc_hash], dtype=np.float32))
            else:
                vecs.append(emb.embed_text(doc.page_content))
                newly_embedded += 1
        return cls(documents=documents, vectors=np.vstack(vecs), embedder=emb), newly_embedded

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        score_threshold: float = 0.0,
    ) -> List[Tuple[KnowledgeDocument, float]]:
        if not self.documents or self.vectors.shape[0] == 0:
            return []
        q_vec = self.embedder.embed_query(query)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return []

        scores = self.vectors @ q_vec
        top_indices = np.argsort(-scores)[:k]
        results: List[Tuple[KnowledgeDocument, float]] = []
        for idx in top_indices:
            score = float(scores[int(idx)])
            if score >= score_threshold:
                results.append((self.documents[int(idx)], max(0.0, min(1.0, score))))
        return results

    def save_local(self, directory: Path | str) -> None:
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        records_path = target / "records.json"
        vectors_path = target / "vectors.npy"
        manifest_path = target / "index_manifest.json"

        records_payload = [doc.to_dict() for doc in self.documents]
        records_path.write_text(json.dumps(records_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        np.save(vectors_path, self.vectors)
        manifest_path.write_text(
            json.dumps(
                {
                    "count": len(self.documents),
                    "dim": int(self.vectors.shape[1]) if self.vectors.ndim == 2 else self.embedder.dim,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load_local(
        cls,
        directory: Path | str,
        embedder: Optional[DeterministicHashEmbedder] = None,
    ) -> "LocalVectorIndex":
        target = Path(directory)
        records_path = target / "records.json"
        vectors_path = target / "vectors.npy"
        manifest_path = target / "index_manifest.json"

        if not records_path.exists() or not vectors_path.exists():
            raise FileNotFoundError(f"Vector index files missing in {target}")

        raw_records = json.loads(records_path.read_text(encoding="utf-8"))
        docs = [KnowledgeDocument.from_dict(item) for item in raw_records]
        vectors = np.load(vectors_path, allow_pickle=False)

        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if int(manifest.get("count", -1)) != len(docs):
                raise ValueError("Vector index manifest count mismatch")

        if len(docs) != int(vectors.shape[0]):
            raise ValueError("Vector count does not match document count")

        return cls(documents=docs, vectors=vectors, embedder=embedder)
