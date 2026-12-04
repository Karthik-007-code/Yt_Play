from __future__ import annotations

from app.schemas import ChatTurn
from app.services.llm import (
    build_deep_link,
    build_rag_messages,
    build_sources,
    extract_cited_ids,
    format_timestamp,
    not_found_message,
)
from app.services.vector_store import RetrievedChunk


def _sample_chunk(idx: int = 0) -> RetrievedChunk:
    return RetrievedChunk(
        video_id="abc123",
        video_title="Python RAG Tutorial",
        channel="TechChannel",
        playlist_id="PL1",
        playlist_title="AI Course",
        chunk_index=idx,
        start_seconds=222.0,
        end_seconds=270.0,
        text="We use Qdrant Cloud for cosine similarity search over transcript chunks.",
        language="en",
        video_url="https://www.youtube.com/watch?v=abc123",
        thumbnail=None,
        score=0.88,
    )


def test_format_timestamp_and_deep_link() -> None:
    assert format_timestamp(0) == "00:00"
    assert format_timestamp(222.4) == "03:42"
    assert format_timestamp(3665) == "1:01:05"
    assert build_deep_link("abc123", 222.9) == "https://youtu.be/abc123?t=222"


def test_extract_cited_ids() -> None:
    text = "Qdrant stores vectors [S1] and Gemini embeds text [S2, S4]."
    assert extract_cited_ids(text) == {"S1", "S2", "S4"}


def test_not_found_message_matches_language() -> None:
    en_msg = not_found_message("What is the price of gold?")
    hi_msg = not_found_message("इस वीडियो में क्या बताया गया है?")
    hinglish_msg = not_found_message("Is video mein kya bataya hai aur kaise kaam karta hai?")

    assert "couldn't find" in en_msg.lower()
    assert "प्लेलिस्ट" in hi_msg
    assert "nahi mila" in hinglish_msg.lower()


def test_build_rag_messages_includes_grounding_and_citations() -> None:
    chunks = [_sample_chunk(0)]
    history = [
        ChatTurn(role="user", content="What database is used?"),
        ChatTurn(role="assistant", content="Qdrant Cloud is used [S1]."),
    ]
    messages = build_rag_messages(
        question="How does it search?",
        chunks=chunks,
        history=history,
    )

    assert messages[0]["role"] == "system"
    assert "ONLY" in messages[0]["content"]
    assert "[S1]" in messages[0]["content"]
    assert messages[1]["content"] == "What database is used?"
    assert messages[-1]["role"] == "user"
    assert '[S1] Video: "Python RAG Tutorial" | Timestamp: 03:42' in messages[-1]["content"]
    assert "How does it search?" in messages[-1]["content"]


def test_build_sources_flags_cited_and_uncited() -> None:
    c1 = _sample_chunk(0)
    c2 = RetrievedChunk(
        video_id="xyz789",
        video_title="Second Video",
        channel="TechChannel",
        playlist_id="PL1",
        playlist_title="AI Course",
        chunk_index=1,
        start_seconds=65.0,
        end_seconds=115.0,
        text="Another snippet.",
        language="hi",
        video_url="https://www.youtube.com/watch?v=xyz789",
        thumbnail=None,
        score=0.61,
    )
    sources = build_sources([c1, c2], "It uses Qdrant Cloud [S1].")
    assert len(sources) == 2
    assert sources[0].id == "S1"
    assert sources[0].cited is True
    assert sources[0].timestamp_label == "03:42"
    assert sources[1].id == "S2"
    assert sources[1].cited is False
