from __future__ import annotations

import logging
import math
import random
import time
from collections.abc import Callable, Sequence
from typing import Any

from google import genai
from google.genai import errors, types

logger = logging.getLogger(__name__)

_MAX_BATCH_SIZE = 100
_RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class EmbeddingError(RuntimeError):
    """Raised when generating embeddings via Gemini fails."""


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """L2-normalise an embedding vector (required for reduced Matryoshka dims)."""
    norm = math.sqrt(sum(float(x) * float(x) for x in vector))
    if norm == 0.0:
        return [float(x) for x in vector]
    return [float(x) / norm for x in vector]


def _is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, errors.APIError):
        code = getattr(exc, "code", None)
        if code is not None:
            return code in _RETRYABLE_STATUS_CODES
        msg = str(exc).lower()
        return any(
            token in msg
            for token in (
                "429",
                "resource_exhausted",
                "rate limit",
                "503",
                "500",
                "unavailable",
            )
        )
    return isinstance(exc, (TimeoutError, ConnectionError))


class EmbeddingService:
    """Wrapper around Google Gemini embeddings with batching, retries, and L2 norm."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        output_dimensionality: int = 768,
        batch_size: int = _MAX_BATCH_SIZE,
        max_retries: int = 4,
        base_delay: float = 1.5,
        inter_batch_delay: float = 0.15,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if batch_size < 1 or batch_size > _MAX_BATCH_SIZE:
            raise ValueError(f"batch_size must be between 1 and {_MAX_BATCH_SIZE}.")
        self.model = model
        self.output_dimensionality = output_dimensionality
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.inter_batch_delay = inter_batch_delay
        self._sleep = sleep_fn
        self._client = (
            client
            if client is not None
            else genai.Client(
                api_key=api_key, http_options=types.HttpOptions(timeout=20000)
            )
        )

    def close(self) -> None:
        self._client.close()

    def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self.output_dimensionality,
        )

        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.models.embed_content(
                    model=self.model,
                    contents=texts,
                    config=config,
                )
                embeddings = getattr(response, "embeddings", None)
                if not embeddings or len(embeddings) != len(texts):
                    raise EmbeddingError(
                        f"Gemini returned unexpected embedding count "
                        f"({len(embeddings) if embeddings else 0} vs {len(texts)})."
                    )
                return [l2_normalize(item.values) for item in embeddings]
            except EmbeddingError:
                raise
            except Exception as exc:
                if not _is_retryable_error(exc) or attempt >= self.max_retries:
                    raise EmbeddingError("Gemini embedding request failed.") from exc
                delay = self.base_delay * (2**attempt) + random.uniform(0.0, 0.5)
                logger.warning(
                    "Gemini embedding transient error (attempt %d/%d): %s; retrying in %.2fs",
                    attempt + 1,
                    self.max_retries + 1,
                    type(exc).__name__,
                    delay,
                )
                self._sleep(delay)

        raise EmbeddingError("Gemini embedding request failed.")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks in batches <= 100 using RETRIEVAL_DOCUMENT."""
        if not texts:
            return []

        results: list[list[float]] = []
        total_batches = (len(texts) + self.batch_size - 1) // self.batch_size
        for batch_idx in range(total_batches):
            start = batch_idx * self.batch_size
            batch = texts[start : start + self.batch_size]
            results.extend(self._embed_batch(batch, task_type="RETRIEVAL_DOCUMENT"))
            if batch_idx + 1 < total_batches and self.inter_batch_delay > 0:
                self._sleep(self.inter_batch_delay)
        return results

    def embed_query(self, query: str) -> list[float]:
        """Embed a single user question using RETRIEVAL_QUERY."""
        vectors = self._embed_batch([query], task_type="RETRIEVAL_QUERY")
        return vectors[0]
