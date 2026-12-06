from dataclasses import dataclass
import re
from typing import Any

from rank_bm25 import BM25Okapi


@dataclass
class BM25Document:
    """
    Represents one document/chunk indexed by BM25.
    """

    chunk_id: str
    text: str
    metadata: dict[str, Any]


class BM25Retriever:
    """
    Sparse keyword retriever using BM25Okapi.

    Features:
    - Stable chunk IDs
    - Metadata preservation
    - Technical identifier support
    - Empty corpus handling
    - Empty query handling
    - Lexical-match filtering
    """

    def __init__(
        self,
        documents: list[BM25Document],
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.documents = list(documents)
        self.k1 = k1
        self.b = b
        self._bm25 = None

        # Pre-tokenize documents once.
        # This avoids tokenizing every document for every query.
        self._tokenized_documents = [
            self._tokenize(document.text)
            for document in self.documents
        ]

        # rank_bm25 cannot initialize an empty corpus.
        if not self.documents:
            return

        self._bm25 = BM25Okapi(
            self._tokenized_documents,
            k1=self.k1,
            b=self.b,
        )

    def add_documents(self, new_documents: list[BM25Document]) -> None:
        """
        Append new documents and refresh the BM25 index.
        """
        if not new_documents:
            return

        existing_ids = {doc.chunk_id for doc in self.documents}
        added = False
        for doc in new_documents:
            if doc.chunk_id not in existing_ids:
                self.documents.append(doc)
                self._tokenized_documents.append(self._tokenize(doc.text))
                existing_ids.add(doc.chunk_id)
                added = True

        if added and self.documents:
            self._bm25 = BM25Okapi(
                self._tokenized_documents,
                k1=self.k1,
                b=self.b,
            )

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """
        Tokenize text while preserving useful technical identifiers.

        Examples:
            API-500
            HTTP_404
            auth_service
            user_id
        """

        if not text:
            return []

        return re.findall(
            r"[A-Za-z0-9_/-]+",
            text.lower(),
        )

    def search(
        self,
        query: str,
        top_k: int = 10,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """
        Search the BM25 index.

        Documents are returned only when they contain at least
        one lexical token from the query.

        BM25 score itself is used for ranking, but a score of
        zero does not automatically mean that the document is
        irrelevant.
        """

        # Empty query
        if not query or not query.strip():
            return []

        # Empty corpus
        if not self.documents:
            return []

        # No BM25 index
        if self._bm25 is None:
            return []

        # Invalid top_k
        if top_k <= 0:
            return []

        query_tokens = self._tokenize(query)

        if not query_tokens:
            return []

        # Get BM25 scores.
        scores = self._bm25.get_scores(query_tokens)

        # Only keep documents with an actual lexical overlap.
        matching_indices = []

        query_token_set = set(query_tokens)

        for index, document_tokens in enumerate(
            self._tokenized_documents
        ):
            if filter_metadata:
                doc_meta = self.documents[index].metadata
                if not all(doc_meta.get(k) == v for k, v in filter_metadata.items()):
                    continue

            document_token_set = set(document_tokens)

            if query_token_set.intersection(document_token_set):
                matching_indices.append(index)

        if not matching_indices:
            return []

        # Rank only documents that actually contain
        # at least one query token.
        ranked_indices = sorted(
            matching_indices,
            key=lambda index: scores[index],
            reverse=True,
        )

        results = []

        for rank, index in enumerate(
            ranked_indices[:top_k],
            start=1,
        ):
            document = self.documents[index]

            results.append(
                {
                    "chunk_id": document.chunk_id,
                    "text": document.text,
                    "metadata": document.metadata,
                    "score": float(scores[index]),
                    "rank": rank,
                }
            )

        return results

    def __len__(self) -> int:
        """
        Return the number of indexed documents.
        """

        return len(self.documents)