from __future__ import annotations

import html
import re
from dataclasses import dataclass

from app.services.youtube import TranscriptSegment

_NOISE_BRACKET_RE = re.compile(
    r"\[(?:\s*(?:music|applause|laughter|cheering|noise|silence|inaudible|"
    r"crosstalk|background\s+music|background\s+noise|sighs|groans|"
    r"clears\s+throat|foreign|संगीत|तालियाँ|हँसी)[^\]]*)\]",
    re.IGNORECASE,
)
_NOISE_PAREN_RE = re.compile(
    r"\((?:\s*(?:music|applause|laughter|cheering|inaudible|संगीत|तालियाँ)[^)]*)\)",
    re.IGNORECASE,
)
_MUSIC_SYMBOL_RE = re.compile(r"[♪♫]+")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class TextChunk:
    chunk_index: int
    start_seconds: float
    end_seconds: float
    text: str
    word_count: int


def count_words_unicode(text: str) -> int:
    """Count words safely across English, Devanagari/Hindi, and Hinglish.

    Using str.split() avoids regex \\w+ boundaries that split Devanagari
    matras/combining vowel signs into separate pseudo-words.
    """
    stripped = text.strip()
    if not stripped:
        return 0
    return len(stripped.split())


def clean_transcript_text(text: str) -> str:
    """Unescape HTML entities, remove caption sound tags, and normalise whitespace."""
    cleaned = html.unescape(text)
    cleaned = _NOISE_BRACKET_RE.sub(" ", cleaned)
    cleaned = _NOISE_PAREN_RE.sub(" ", cleaned)
    cleaned = _MUSIC_SYMBOL_RE.sub(" ", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def chunk_transcript(
    segments: list[TranscriptSegment],
    min_duration: float = 40.0,
    target_duration: float = 50.0,
    max_duration: float = 60.0,
    target_words: int = 180,
    max_words: int = 250,
    overlap_seconds: float = 10.0,
) -> list[TextChunk]:
    """Merge transcript segments into ~40-60s (~150-250 word) overlapping chunks."""
    cleaned_segments: list[TranscriptSegment] = []
    for seg in segments:
        cleaned = clean_transcript_text(seg.text)
        if not cleaned:
            continue
        cleaned_segments.append(
            TranscriptSegment(
                text=cleaned,
                start=max(0.0, float(seg.start)),
                duration=max(0.0, float(seg.duration)),
            )
        )

    if not cleaned_segments:
        return []

    chunks: list[TextChunk] = []
    n = len(cleaned_segments)
    start_idx = 0
    chunk_index = 0

    while start_idx < n:
        chunk_start = cleaned_segments[start_idx].start
        texts: list[str] = []
        total_words = 0
        end_idx = start_idx
        chunk_end = chunk_start + cleaned_segments[start_idx].duration

        for j in range(start_idx, n):
            seg = cleaned_segments[j]
            seg_end = seg.start + seg.duration
            seg_words = count_words_unicode(seg.text)

            if j > start_idx:
                candidate_duration = seg_end - chunk_start
                candidate_words = total_words + seg_words
                if candidate_duration > max_duration or candidate_words > max_words:
                    break

            texts.append(seg.text)
            total_words += seg_words
            end_idx = j
            chunk_end = max(chunk_end, seg_end)
            current_duration = chunk_end - chunk_start

            if (
                current_duration >= min_duration
                and (current_duration >= target_duration or total_words >= target_words)
            ) or total_words >= max_words:
                break

        joined_text = _WHITESPACE_RE.sub(" ", " ".join(texts)).strip()
        if joined_text:
            chunks.append(
                TextChunk(
                    chunk_index=chunk_index,
                    start_seconds=round(chunk_start, 2),
                    end_seconds=round(max(chunk_end, chunk_start), 2),
                    text=joined_text,
                    word_count=count_words_unicode(joined_text),
                )
            )
            chunk_index += 1

        if end_idx >= n - 1:
            break

        overlap_cutoff = chunk_end - overlap_seconds
        next_start_idx = end_idx + 1
        for k in range(end_idx, start_idx, -1):
            seg_end = cleaned_segments[k].start + cleaned_segments[k].duration
            if seg_end > overlap_cutoff:
                next_start_idx = k
            else:
                break

        # Guarantee strict forward progress even if a single segment spans > overlap_seconds.
        start_idx = max(start_idx + 1, next_start_idx)

    return chunks
