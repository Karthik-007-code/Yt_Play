from __future__ import annotations

from app.services.chunker import (
    chunk_transcript,
    clean_transcript_text,
    count_words_unicode,
)
from app.services.youtube import TranscriptSegment


def test_unicode_word_counting_hindi_devanagari() -> None:
    hindi_text = "नमस्ते दोस्तों आज हम पायथन और कृत्रिम बुद्धिमत्ता सीखेंगे"
    assert count_words_unicode(hindi_text) == 9
    assert count_words_unicode("   ") == 0


def test_clean_transcript_text_removes_noise_and_normalizes_whitespace() -> None:
    raw = "  [Music] Hello &amp; welcome! ♪ [Applause]   [संगीत]   Let&#39;s start. "
    assert clean_transcript_text(raw) == "Hello & welcome! Let's start."


def test_chunk_transcript_window_and_overlap_english() -> None:
    segments = [
        TranscriptSegment(
            text=f"Segment {i} explains how vector search and embeddings work in practice.",
            start=float(i * 10),
            duration=10.0,
        )
        for i in range(12)
    ]

    chunks = chunk_transcript(segments)
    assert len(chunks) >= 2

    # First chunk should span ~40-60 seconds
    assert 40.0 <= (chunks[0].end_seconds - chunks[0].start_seconds) <= 60.0
    assert chunks[0].chunk_index == 0

    # Overlap should place chunk 1 start ~10s before chunk 0 end
    overlap = chunks[0].end_seconds - chunks[1].start_seconds
    assert 9.0 <= overlap <= 11.0
    assert "Segment 4" in chunks[0].text
    assert "Segment 4" in chunks[1].text


def test_chunk_transcript_hindi_sample() -> None:
    hindi_segments = [
        TranscriptSegment(
            text="नमस्ते दोस्तों आज के वीडियो में हम मशीन लर्निंग के बारे में विस्तार से बात करेंगे।",
            start=0.0,
            duration=15.0,
        ),
        TranscriptSegment(
            text="[संगीत] सबसे पहले समझते हैं कि वेक्टर डेटाबेस और एम्बेडिंग कैसे काम करते हैं।",
            start=15.0,
            duration=15.0,
        ),
        TranscriptSegment(
            text="जब आप कोई प्रश्न पूछते हैं तो सिस्टम सबसे प्रासंगिक भाग खोजता है।",
            start=30.0,
            duration=15.0,
        ),
        TranscriptSegment(
            text="इसके बाद भाषा मॉडल केवल उन्हीं संदर्भों के आधार पर सटीक उत्तर देता है।",
            start=45.0,
            duration=15.0,
        ),
        TranscriptSegment(
            text="इससे गलत जानकारी या मनगढ़ंत उत्तर बनने की संभावना बहुत कम हो जाती है।",
            start=60.0,
            duration=15.0,
        ),
    ]

    chunks = chunk_transcript(hindi_segments)
    assert len(chunks) >= 2
    assert "[संगीत]" not in chunks[0].text
    assert "नमस्ते दोस्तों" in chunks[0].text
    assert chunks[0].word_count > 10
    # Overlap check on Hindi chunks
    assert chunks[1].start_seconds < chunks[0].end_seconds


def test_chunk_transcript_empty_or_noise_only() -> None:
    segments = [
        TranscriptSegment(text="[Music]", start=0.0, duration=5.0),
        TranscriptSegment(text=" ♪  [Applause] ", start=5.0, duration=5.0),
    ]
    assert chunk_transcript(segments) == []
