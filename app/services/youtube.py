from __future__ import annotations

import logging
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import parse_qs, urlparse

import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    AgeRestricted,
    CouldNotRetrieveTranscript,
    InvalidVideoId,
    IpBlocked,
    NoTranscriptFound,
    PoTokenRequired,
    RequestBlocked,
    TranscriptsDisabled,
    VideoUnavailable,
    VideoUnplayable,
    YouTubeDataUnparsable,
    YouTubeRequestFailed,
)

logger = logging.getLogger(__name__)

_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class YouTubeURLError(ValueError):
    """Raised when a URL is not a valid YouTube video or playlist URL."""


class YouTubeFetchError(RuntimeError):
    """Raised when playlist/video metadata cannot be retrieved from YouTube."""


class TranscriptSkippedError(RuntimeError):
    """Raised when a single video's transcript cannot be fetched and should be skipped."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


@dataclass(frozen=True)
class ParsedYouTubeURL:
    kind: Literal["playlist", "video"]
    playlist_id: str
    video_id: str | None
    canonical_url: str


@dataclass(frozen=True)
class VideoMetadata:
    video_id: str
    title: str
    channel: str | None
    duration: float | None
    thumbnail: str | None
    video_url: str
    unavailable_reason: str | None = None


@dataclass(frozen=True)
class PlaylistMetadata:
    playlist_id: str
    title: str
    videos: list[VideoMetadata]


@dataclass(frozen=True)
class TranscriptSegment:
    text: str
    start: float
    duration: float


@dataclass(frozen=True)
class TranscriptResult:
    video_id: str
    language_code: str
    is_generated: bool
    segments: list[TranscriptSegment]


def _validate_id(value: str, label: str) -> str:
    if not value or not _SAFE_ID_RE.match(value):
        raise YouTubeURLError(f"Invalid YouTube {label} ID.")
    return value


def parse_youtube_url(url: str) -> ParsedYouTubeURL:
    """Parse a YouTube playlist URL, watch+list URL, or single video URL."""
    raw = url.strip()
    if not raw:
        raise YouTubeURLError("URL cannot be empty.")

    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"}:
        raise YouTubeURLError("URL must start with http:// or https://.")

    host = (parsed.hostname or "").lower()
    if host not in _YOUTUBE_HOSTS:
        raise YouTubeURLError("URL must be a valid youtube.com or youtu.be link.")

    query = parse_qs(parsed.query)
    path_parts = [part for part in parsed.path.split("/") if part]

    video_id: str | None = None
    if host in {"youtu.be", "www.youtu.be"}:
        if path_parts:
            video_id = _validate_id(path_parts[0], "video")
    else:
        if parsed.path == "/watch" and "v" in query and query["v"]:
            video_id = _validate_id(query["v"][0], "video")
        elif len(path_parts) >= 2 and path_parts[0] in {"shorts", "live", "embed", "v"}:
            video_id = _validate_id(path_parts[1], "video")

    list_vals = query.get("list")
    if list_vals and list_vals[0]:
        playlist_id = _validate_id(list_vals[0], "playlist")
        return ParsedYouTubeURL(
            kind="playlist",
            playlist_id=playlist_id,
            video_id=video_id,
            canonical_url=f"https://www.youtube.com/playlist?list={playlist_id}",
        )

    if video_id:
        return ParsedYouTubeURL(
            kind="video",
            playlist_id=f"video:{video_id}",
            video_id=video_id,
            canonical_url=f"https://www.youtube.com/watch?v={video_id}",
        )

    raise YouTubeURLError(
        "Could not find a YouTube playlist ID (list=) or video ID in the URL."
    )


def _pick_thumbnail(entry: dict[str, Any], video_id: str) -> str:
    thumb = entry.get("thumbnail")
    if isinstance(thumb, str) and thumb.startswith("http"):
        return thumb
    thumbnails = entry.get("thumbnails")
    if isinstance(thumbnails, list) and thumbnails:
        last = thumbnails[-1]
        if isinstance(last, dict) and isinstance(last.get("url"), str):
            return last["url"]
    return f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg"


def _unavailable_reason(entry: dict[str, Any]) -> str | None:
    title = (entry.get("title") or "").strip()
    availability = (entry.get("availability") or "").lower()
    if title == "[Private video]" or availability == "private":
        return "Private video"
    if title == "[Deleted video]":
        return "Deleted video"
    if availability in {"needs_auth", "subscriber_only"}:
        return "Video requires authentication"
    return None


def list_playlist_videos(
    parsed: ParsedYouTubeURL,
    max_videos: int = 50,
    ydl_factory: Callable[[dict[str, Any]], Any] | None = None,
) -> PlaylistMetadata:
    """List video metadata for a YouTube playlist or single video via yt-dlp."""
    ydl_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "extract_flat": "in_playlist" if parsed.kind == "playlist" else True,
        "ignoreerrors": True,
    }
    if parsed.kind == "playlist":
        ydl_opts["playlistend"] = max_videos

    factory = ydl_factory or yt_dlp.YoutubeDL
    try:
        with factory(ydl_opts) as ydl:
            info = ydl.extract_info(parsed.canonical_url, download=False)
    except yt_dlp.utils.DownloadError as exc:
        raise YouTubeFetchError(f"Failed to fetch YouTube metadata: {exc}") from exc
    except Exception as exc:
        raise YouTubeFetchError(f"Unexpected error fetching YouTube metadata: {exc}") from exc

    if not info or not isinstance(info, dict):
        raise YouTubeFetchError(
            "Playlist or video is empty, private, or unavailable."
        )

    if parsed.kind == "video":
        vid = str(info.get("id") or parsed.video_id or "")
        if not vid:
            raise YouTubeFetchError("Could not extract video ID from YouTube.")
        title = str(info.get("title") or vid)
        channel = info.get("channel") or info.get("uploader")
        duration = info.get("duration")
        video = VideoMetadata(
            video_id=vid,
            title=title,
            channel=str(channel) if channel else None,
            duration=float(duration) if duration is not None else None,
            thumbnail=_pick_thumbnail(info, vid),
            video_url=f"https://www.youtube.com/watch?v={vid}",
            unavailable_reason=_unavailable_reason(info),
        )
        return PlaylistMetadata(
            playlist_id=parsed.playlist_id,
            title=title,
            videos=[video],
        )

    raw_entries = info.get("entries") or []
    videos: list[VideoMetadata] = []
    seen_ids: set[str] = set()
    for entry in raw_entries:
        if not entry or not isinstance(entry, dict):
            continue
        vid = entry.get("id")
        if not vid or not isinstance(vid, str):
            continue
        if vid in seen_ids:
            continue
        seen_ids.add(vid)
        title = str(entry.get("title") or vid)
        channel = entry.get("channel") or entry.get("uploader") or info.get("uploader")
        duration = entry.get("duration")
        videos.append(
            VideoMetadata(
                video_id=vid,
                title=title,
                channel=str(channel) if channel else None,
                duration=float(duration) if duration is not None else None,
                thumbnail=_pick_thumbnail(entry, vid),
                video_url=f"https://www.youtube.com/watch?v={vid}",
                unavailable_reason=_unavailable_reason(entry),
            )
        )
        if len(videos) >= max_videos:
            break

    if not videos:
        raise YouTubeFetchError(
            "Playlist contains no accessible videos (it may be empty or private)."
        )

    playlist_title = str(info.get("title") or parsed.playlist_id)
    return PlaylistMetadata(
        playlist_id=parsed.playlist_id,
        title=playlist_title,
        videos=videos,
    )


def _transcript_priority(transcript: Any) -> tuple[int, str]:
    """Return sort key implementing manual hi -> manual en -> auto hi -> auto en -> any."""
    code = (getattr(transcript, "language_code", "") or "").lower()
    is_generated = bool(getattr(transcript, "is_generated", False))

    if not is_generated:
        if code == "hi":
            return (0, code)
        if code.startswith("hi-"):
            return (1, code)
        if code == "en":
            return (2, code)
        if code.startswith("en-"):
            return (3, code)
        return (8, code)

    if code == "hi":
        return (4, code)
    if code.startswith("hi-"):
        return (5, code)
    if code == "en":
        return (6, code)
    if code.startswith("en-"):
        return (7, code)
    return (9, code)


def select_best_transcript(transcript_list: Any) -> Any:
    """Select the highest-priority transcript from a TranscriptList iterable."""
    candidates = list(transcript_list)
    if not candidates:
        raise TranscriptSkippedError("No transcripts available for this video")
    return min(candidates, key=_transcript_priority)


def _reason_for_transcript_error(exc: Exception) -> str:
    if isinstance(exc, TranscriptsDisabled):
        return "Transcripts are disabled for this video"
    if isinstance(exc, NoTranscriptFound):
        return "No transcript available for this video"
    if isinstance(exc, AgeRestricted):
        return "Age-restricted video"
    if isinstance(exc, VideoUnavailable):
        return "Video is unavailable or private"
    if isinstance(exc, VideoUnplayable):
        return "Video is unplayable"
    if isinstance(exc, InvalidVideoId):
        return "Invalid video ID"
    if isinstance(exc, PoTokenRequired):
        return "YouTube requires a PO token for this video"
    if isinstance(exc, YouTubeDataUnparsable):
        return "Could not parse YouTube transcript data"
    return f"Transcript unavailable ({type(exc).__name__})"


def fetch_transcript(
    video_id: str,
    max_retries: int = 4,
    base_delay: float = 1.5,
    api_factory: Callable[[], Any] = YouTubeTranscriptApi,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> TranscriptResult:
    """Fetch the preferred transcript for a video with exponential backoff on rate limits."""
    last_rate_error: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            api = api_factory()
            transcript_list = api.list(video_id)
            chosen = select_best_transcript(transcript_list)
            fetched = chosen.fetch()

            segments: list[TranscriptSegment] = []
            for item in fetched:
                text = getattr(item, "text", None)
                start = getattr(item, "start", None)
                duration = getattr(item, "duration", None)
                if text is None and isinstance(item, dict):
                    text = item.get("text", "")
                    start = item.get("start", 0.0)
                    duration = item.get("duration", 0.0)
                segments.append(
                    TranscriptSegment(
                        text=str(text or ""),
                        start=float(start or 0.0),
                        duration=float(duration or 0.0),
                    )
                )

            if not segments:
                raise TranscriptSkippedError("Transcript is empty")

            language_code = str(
                getattr(fetched, "language_code", None)
                or getattr(chosen, "language_code", "unknown")
            )
            is_generated = bool(
                getattr(
                    fetched,
                    "is_generated",
                    getattr(chosen, "is_generated", False),
                )
            )
            return TranscriptResult(
                video_id=video_id,
                language_code=language_code,
                is_generated=is_generated,
                segments=segments,
            )

        except TranscriptSkippedError:
            raise
        except (IpBlocked, RequestBlocked, YouTubeRequestFailed) as exc:
            last_rate_error = exc
            if attempt >= max_retries:
                break
            delay = base_delay * (2**attempt) + random.uniform(0.0, 0.5)
            logger.warning(
                "YouTube rate limit/transient error for video_id=%s (attempt %d/%d): %s; retrying in %.2fs",
                video_id,
                attempt + 1,
                max_retries + 1,
                type(exc).__name__,
                delay,
            )
            sleep_fn(delay)
        except CouldNotRetrieveTranscript as exc:
            raise TranscriptSkippedError(_reason_for_transcript_error(exc)) from exc
        except Exception as exc:
            logger.warning(
                "Unexpected transcript error for video_id=%s: %s",
                video_id,
                exc,
            )
            raise TranscriptSkippedError(f"Transcript error: {type(exc).__name__}") from exc

    raise TranscriptSkippedError(
        f"YouTube rate limited / blocked ({type(last_rate_error).__name__})"
    )
