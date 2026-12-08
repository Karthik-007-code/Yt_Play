from __future__ import annotations

from dataclasses import dataclass

import pytest
from youtube_transcript_api._errors import IpBlocked, TranscriptsDisabled

from app.services.youtube import (
    ParsedYouTubeURL,
    TranscriptSkippedError,
    YouTubeURLError,
    fetch_transcript,
    list_playlist_videos,
    parse_youtube_url,
    select_best_transcript,
)


class TestParseYouTubeURL:
    def test_playlist_url(self) -> None:
        parsed = parse_youtube_url("https://www.youtube.com/playlist?list=PLabc123_XYZ")
        assert parsed.kind == "playlist"
        assert parsed.playlist_id == "PLabc123_XYZ"
        assert parsed.video_id is None
        assert (
            parsed.canonical_url == "https://www.youtube.com/playlist?list=PLabc123_XYZ"
        )

    def test_watch_url_with_list_defaults_to_single_video(self) -> None:
        parsed = parse_youtube_url(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PLxyz999&index=2"
        )
        assert parsed.kind == "video"
        assert parsed.playlist_id == "video:dQw4w9WgXcQ"

    def test_watch_url_can_explicitly_select_list(self) -> None:
        parsed = parse_youtube_url(
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PLxyz999&index=2",
            prefer_single_video=False,
        )
        assert parsed.kind == "playlist"
        assert parsed.playlist_id == "PLxyz999"
        assert parsed.video_id == "dQw4w9WgXcQ"

    def test_single_video_watch_url(self) -> None:
        parsed = parse_youtube_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
        assert parsed.kind == "video"
        assert parsed.playlist_id == "video:dQw4w9WgXcQ"
        assert parsed.video_id == "dQw4w9WgXcQ"

    def test_youtu_be_short_url(self) -> None:
        parsed = parse_youtube_url("https://youtu.be/dQw4w9WgXcQ?t=42")
        assert parsed.kind == "video"
        assert parsed.playlist_id == "video:dQw4w9WgXcQ"
        assert parsed.video_id == "dQw4w9WgXcQ"

    def test_shorts_url(self) -> None:
        parsed = parse_youtube_url("https://youtube.com/shorts/abcDEF_123")
        assert parsed.kind == "video"
        assert parsed.playlist_id == "video:abcDEF_123"
        assert parsed.video_id == "abcDEF_123"

    @pytest.mark.parametrize(
        "bad_url",
        [
            "",
            "not a url",
            "ftp://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "https://vimeo.com/123456",
            "https://www.youtube.com/",
            "https://www.youtube.com/watch",
        ],
    )
    def test_invalid_urls_raise(self, bad_url: str) -> None:
        with pytest.raises(YouTubeURLError):
            parse_youtube_url(bad_url)


@dataclass
class _FakeTranscript:
    language_code: str
    is_generated: bool
    snippets: list[dict] = None  # type: ignore[assignment]

    def fetch(self):
        return self.snippets or []


class TestTranscriptSelectionAndFetch:
    def test_language_preference_order(self) -> None:
        auto_en = _FakeTranscript("en", True)
        auto_hi = _FakeTranscript("hi", True)
        manual_en = _FakeTranscript("en", False)
        manual_hi = _FakeTranscript("hi", False)
        manual_fr = _FakeTranscript("fr", False)

        assert (
            select_best_transcript([auto_en, auto_hi, manual_en, manual_hi])
            is manual_hi
        )
        assert select_best_transcript([auto_en, auto_hi, manual_en]) is manual_en
        assert select_best_transcript([auto_en, auto_hi, manual_fr]) is auto_hi
        assert select_best_transcript([auto_en, manual_fr]) is auto_en
        assert select_best_transcript([manual_fr]) is manual_fr

    def test_fetch_transcript_retries_on_rate_limit(self) -> None:
        class _FakeApi:
            calls = 0

            def list(self, video_id: str):
                _FakeApi.calls += 1
                if _FakeApi.calls < 2:
                    raise IpBlocked(video_id)
                return [
                    _FakeTranscript(
                        "hi",
                        False,
                        [{"text": "नमस्ते", "start": 0.0, "duration": 3.0}],
                    )
                ]

        sleeps: list[float] = []
        result = fetch_transcript(
            "vid123",
            max_retries=2,
            base_delay=0.1,
            api_factory=_FakeApi,
            sleep_fn=sleeps.append,
        )
        assert result.language_code == "hi"
        assert len(result.segments) == 1
        assert result.segments[0].text == "नमस्ते"
        assert len(sleeps) == 1

    def test_fetch_transcript_skips_disabled_without_retry(self) -> None:
        class _DisabledApi:
            calls = 0

            def list(self, video_id: str):
                _DisabledApi.calls += 1
                raise TranscriptsDisabled(video_id)

        sleeps: list[float] = []
        with pytest.raises(TranscriptSkippedError, match="disabled"):
            fetch_transcript(
                "vid123",
                max_retries=3,
                api_factory=_DisabledApi,
                sleep_fn=sleeps.append,
            )
        assert _DisabledApi.calls == 1
        assert sleeps == []


class TestListPlaylistVideos:
    def test_enforces_max_videos_and_marks_private(self) -> None:
        class _FakeYDL:
            def __init__(self, opts: dict) -> None:
                self.opts = opts

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb) -> None:
                return None

            def extract_info(self, url: str, download: bool = False):
                return {
                    "title": "Test Playlist",
                    "entries": [
                        {
                            "id": "v1",
                            "title": "Intro",
                            "channel": "Ch1",
                            "duration": 120,
                        },
                        {"id": "v2", "title": "[Private video]"},
                        {
                            "id": "v3",
                            "title": "Deep Dive",
                            "uploader": "Ch1",
                            "duration": 300,
                        },
                    ],
                }

        parsed = ParsedYouTubeURL(
            kind="playlist",
            playlist_id="PL1",
            video_id=None,
            canonical_url="https://www.youtube.com/playlist?list=PL1",
        )
        meta = list_playlist_videos(parsed, max_videos=2, ydl_factory=_FakeYDL)
        assert meta.title == "Test Playlist"
        assert len(meta.videos) == 2
        assert meta.videos[0].unavailable_reason is None
        assert meta.videos[1].unavailable_reason == "Private video"
