"""
Feature 4 - RAG-Based Knowledge Retrieval
CSE 498 Mental Health Counselor Training App

Pipeline:
1. Load curated mental-health training documents.
2. Split documents into paragraph-level chunks.
3. Encode chunks with SentenceTransformer.
4. Build a FAISS cosine-similarity index.
5. Retrieve Top-k evidence passages for a query.

The retrieved passages are intended to support counselor training.
They are not a clinical diagnosis or a substitute for professional care.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional
import json

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_KNOWLEDGE_DIR = Path(__file__).parent / "knowledge_base"


@dataclass
class KnowledgeChunk:
    chunk_id: str
    title: str
    source: str
    url: str
    text: str

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


def _parse_document(path: Path) -> Dict[str, str]:
    """
    Parse a simple curated text document.

    Expected header format:
        TITLE: ...
        SOURCE: ...
        URL: ...
        ---
        paragraph 1

        paragraph 2
    """
    raw = path.read_text(encoding="utf-8").strip()

    if "\n---\n" not in raw:
        raise ValueError(
            f"{path.name} is missing the metadata separator '---'."
        )

    header, body = raw.split("\n---\n", 1)

    metadata = {}
    for line in header.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        metadata[key.strip().lower()] = value.strip()

    required = ("title", "source", "url")
    missing = [key for key in required if not metadata.get(key)]
    if missing:
        raise ValueError(
            f"{path.name} is missing metadata fields: {missing}"
        )

    metadata["body"] = body.strip()
    return metadata


def load_knowledge_base(
    knowledge_dir: Path | str = DEFAULT_KNOWLEDGE_DIR,
) -> List[KnowledgeChunk]:
    """
    Load all .txt documents from the knowledge base.

    Each non-empty paragraph becomes one retrieval chunk.
    """
    knowledge_dir = Path(knowledge_dir)

    if not knowledge_dir.exists():
        raise FileNotFoundError(
            f"Knowledge base directory not found: {knowledge_dir}"
        )

    chunks: List[KnowledgeChunk] = []

    for path in sorted(knowledge_dir.glob("*.txt")):
        doc = _parse_document(path)

        paragraphs = [
            paragraph.strip()
            for paragraph in doc["body"].split("\n\n")
            if paragraph.strip()
        ]

        for index, paragraph in enumerate(paragraphs, start=1):
            chunks.append(
                KnowledgeChunk(
                    chunk_id=f"{path.stem}_{index}",
                    title=doc["title"],
                    source=doc["source"],
                    url=doc["url"],
                    text=paragraph,
                )
            )

    if not chunks:
        raise ValueError(
            f"No knowledge chunks were loaded from {knowledge_dir}."
        )

    return chunks


class RAGRetriever:
    """
    Lightweight local retriever using Sentence Transformers + FAISS.

    FAISS IndexFlatIP is used with normalized embeddings, which makes
    inner-product similarity equivalent to cosine similarity.
    """

    def __init__(
        self,
        knowledge_dir: Path | str = DEFAULT_KNOWLEDGE_DIR,
        model_name: str = DEFAULT_MODEL_NAME,
        device: Optional[str] = None,
    ):
        self.knowledge_dir = Path(knowledge_dir)
        self.model_name = model_name

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        self.chunks = load_knowledge_base(self.knowledge_dir)

        self.model = SentenceTransformer(
            self.model_name,
            device=self.device,
        )

        texts = [chunk.text for chunk in self.chunks]

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")

        self.embedding_dim = int(embeddings.shape[1])

        self.index = faiss.IndexFlatIP(self.embedding_dim)
        self.index.add(embeddings)

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        min_score: Optional[float] = None,
    ) -> List[Dict]:
        """
        Retrieve the most relevant knowledge chunks.

        Returns dictionaries containing:
        rank, score, chunk_id, title, source, url, text
        """
        query = str(query or "").strip()
        if not query:
            return []

        top_k = max(1, min(int(top_k), len(self.chunks)))

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")

        scores, indices = self.index.search(
            query_embedding,
            top_k,
        )

        results: List[Dict] = []

        for rank, (score, idx) in enumerate(
            zip(scores[0], indices[0]),
            start=1,
        ):
            if idx < 0:
                continue

            score = float(score)

            if min_score is not None and score < min_score:
                continue

            chunk = self.chunks[int(idx)]

            item = chunk.to_dict()
            item.update(
                {
                    "rank": rank,
                    "score": score,
                }
            )
            results.append(item)

        return results

    def build_context(
        self,
        query: str,
        top_k: int = 3,
    ) -> str:
        """
        Format retrieved evidence for a downstream Gemini prompt.
        """
        results = self.retrieve(query, top_k=top_k)

        if not results:
            return "No relevant knowledge passages were retrieved."

        blocks = []

        for item in results:
            blocks.append(
                f"[Source {item['rank']}]\n"
                f"Title: {item['title']}\n"
                f"Organization: {item['source']}\n"
                f"URL: {item['url']}\n"
                f"Evidence: {item['text']}"
            )

        return "\n\n".join(blocks)


def print_results(results: List[Dict]) -> None:
    if not results:
        print("No results.")
        return

    for item in results:
        print("=" * 80)
        print(
            f"Rank {item['rank']} | "
            f"Score: {item['score']:.4f}"
        )
        print(f"Title:  {item['title']}")
        print(f"Source: {item['source']}")
        print(f"URL:    {item['url']}")
        print(f"Text:   {item['text']}")


if __name__ == "__main__":
    print("Initializing Feature 4 RAG retriever...")
    retriever = RAGRetriever()

    print(f"Embedding model: {retriever.model_name}")
    print(f"Device: {retriever.device}")
    print(f"Knowledge chunks: {len(retriever.chunks)}")
    print()

    test_queries = [
        "A college student feels anxious, cannot sleep, and worries about falling behind.",
        "The patient has lost interest in hobbies and has very low energy.",
        "How can a counselor use reflective listening and open-ended questions?",
    ]

    for query in test_queries:
        print("\n" + "#" * 80)
        print("QUERY:", query)
        print_results(retriever.retrieve(query, top_k=3))
