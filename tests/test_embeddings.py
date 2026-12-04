from __future__ import annotations

import math
from dataclasses import dataclass

import pytest
from google.genai import errors

from app.services.embeddings import EmbeddingError, EmbeddingService, l2_normalize


def test_l2_normalize_unit_length() -> None:
    vec = l2_normalize([3.0, 4.0, 0.0])
    norm = math.sqrt(sum(x * x for x in vec))
    assert math.isclose(norm, 1.0, rel_tol=1e-6)
    assert math.isclose(vec[0], 0.6, rel_tol=1e-6)
    assert math.isclose(vec[1], 0.8, rel_tol=1e-6)


def test_l2_normalize_zero_vector() -> None:
    assert l2_normalize([0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0]


@dataclass
class _FakeEmbedding:
    values: list[float]


@dataclass
class _FakeEmbedResponse:
    embeddings: list[_FakeEmbedding]


class _FakeModels:
    def __init__(self, fail_times: int = 0, fail_code: int = 429) -> None:
        self.calls: list[dict] = []
        self.fail_times = fail_times
        self.fail_code = fail_code

    def embed_content(self, model: str, contents: list[str], config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if len(self.calls) <= self.fail_times:
            raise errors.APIError(self.fail_code, {"error": {"message": "Rate limited"}})
        return _FakeEmbedResponse(
            embeddings=[_FakeEmbedding(values=[3.0, 4.0, 0.0]) for _ in contents]
        )


class _FakeClient:
    def __init__(self, models: _FakeModels) -> None:
        self.models = models


def test_embedding_batching_normalization_and_task_types() -> None:
    models = _FakeModels()
    service = EmbeddingService(
        api_key="test-key",
        output_dimensionality=3,
        batch_size=2,
        inter_batch_delay=0.0,
        client=_FakeClient(models),
    )

    docs = ["text 1", "text 2", "text 3", "text 4", "text 5"]
    doc_vecs = service.embed_documents(docs)
    assert len(doc_vecs) == 5
    assert len(models.calls) == 3
    assert [len(c["contents"]) for c in models.calls] == [2, 2, 1]
    assert models.calls[0]["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert models.calls[0]["config"].output_dimensionality == 3
    assert math.isclose(math.sqrt(sum(x * x for x in doc_vecs[0])), 1.0, rel_tol=1e-6)

    q_vec = service.embed_query("my query")
    assert models.calls[-1]["config"].task_type == "RETRIEVAL_QUERY"
    assert math.isclose(math.sqrt(sum(x * x for x in q_vec)), 1.0, rel_tol=1e-6)


def test_embedding_retries_on_429_and_fails_on_400() -> None:
    sleeps: list[float] = []
    retry_models = _FakeModels(fail_times=2, fail_code=429)
    service = EmbeddingService(
        api_key="test-key",
        output_dimensionality=3,
        max_retries=3,
        base_delay=0.1,
        client=_FakeClient(retry_models),
        sleep_fn=sleeps.append,
    )
    vec = service.embed_query("hello")
    assert len(vec) == 3
    assert len(sleeps) == 2

    bad_models = _FakeModels(fail_times=1, fail_code=400)
    bad_service = EmbeddingService(
        api_key="test-key",
        output_dimensionality=3,
        max_retries=3,
        client=_FakeClient(bad_models),
        sleep_fn=sleeps.append,
    )
    with pytest.raises(EmbeddingError):
        bad_service.embed_query("hello")
    assert len(bad_models.calls) == 1
