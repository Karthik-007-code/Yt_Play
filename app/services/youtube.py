from __future__ import annotations

import json
import logging
import random
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from html import unescape
from typing import Any, Literal
from urllib.parse import parse_qs, urlparse

import requests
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
_VTT_TIMESTAMP_RE = re.compile(
    r"(?:(\d+):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d+):)?(\d{2}):(\d{2})[.,](\d{3})"
)
_TAG_RE = re.compile(r"<[^>]+>")


class _YouTubeSession(requests.Session):
    def request(self, method, url, **kwargs):
        kwargs.setdefault("timeout", (5, 15))
        return super().request(method, url, **kwargs)


def _transcript_client():
    return YouTubeTranscriptApi(http_client=_YouTubeSession())


class _QuietExtractor:
    def debug(self, message):
        pass

    def warning(self, message):
        pass

    def error(self, message):
        logger.warning("YouTube metadata extraction failed.")


class YouTubeURLError(ValueError):
    """Raised when a URL is not a valid YouTube video or playlist URL."""


class YouTubeFetchError(RuntimeError):
    """Raised when playlist/video metadata cannot be retrieved from YouTube."""


class TranscriptSkippedError(RuntimeError):
    """Raised when a single video's transcript cannot be fetched and should be skipped."""

    def __init__(self, reason: str, *, retryable: bool = False) -> None:
        self.reason = reason
        self.retryable = retryable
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


@dataclass(frozen=True)
class VideoTranscriptOutcome:
    video: VideoMetadata
    transcript: TranscriptResult | None
    skip_reason: str | None = None


def _validate_id(value: str, label: str) -> str:
    if not value or not _SAFE_ID_RE.match(value):
        raise YouTubeURLError(f"Invalid YouTube {label} ID.")
    return value


def parse_youtube_url(
    url: str,
    prefer_single_video: bool = True,
) -> ParsedYouTubeURL:
    """Parse a YouTube playlist URL, watch+list URL, or single video URL.

    When `prefer_single_video=True` (default), URLs like `/watch?v=ABC&list=...`
    resolve to the single video unless the URL path is explicitly `/playlist`.
    Auto-generated Radio/Mix lists (`list=RD...`) always resolve to the single video
    when a `video_id` is present.
    """
    raw = url.strip()
    if not raw:
        raise YouTubeURLError("URL cannot be empty.")

    try:
        parsed = urlparse(raw)
    except ValueError as exc:
        raise YouTubeURLError("Use a valid YouTube link.") from exc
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
        is_explicit_playlist = parsed.path == "/playlist" or video_id is None
        is_auto_mix = playlist_id.startswith("RD") and video_id is not None

        if not is_auto_mix and (is_explicit_playlist or not prefer_single_video):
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
        "logger": _QuietExtractor(),
        "socket_timeout": 15,
        "retries": 2,
        "extractor_retries": 2,
        "skip_download": True,
        "extract_flat": "in_playlist" if parsed.kind == "playlist" else False,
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
        raise YouTubeFetchError(
            f"Unexpected error fetching YouTube metadata: {exc}"
        ) from exc

    if not info or not isinstance(info, dict):
        raise YouTubeFetchError("Playlist or video is empty, private, or unavailable.")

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
        if not isinstance(vid, str) or not _SAFE_ID_RE.fullmatch(vid) or len(vid) > 64:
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


def _language_priority(code: str, is_generated: bool) -> tuple[int, str]:
    """Return sort key implementing manual hi -> manual en -> auto hi -> auto en -> any."""
    normalized = (code or "").lower()

    if not is_generated:
        if normalized == "hi":
            return (0, normalized)
        if normalized.startswith("hi-"):
            return (1, normalized)
        if normalized == "en":
            return (2, normalized)
        if normalized.startswith("en-"):
            return (3, normalized)
        return (8, normalized)

    if normalized == "hi":
        return (4, normalized)
    if normalized.startswith("hi-"):
        return (5, normalized)
    if normalized == "en":
        return (6, normalized)
    if normalized.startswith("en-"):
        return (7, normalized)
    return (9, normalized)


def _transcript_priority(transcript: Any) -> tuple[int, str]:
    code = getattr(transcript, "language_code", "") or ""
    is_generated = bool(getattr(transcript, "is_generated", False))
    return _language_priority(code, is_generated)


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


def _parse_json3_subtitles(raw_text: str) -> list[TranscriptSegment]:
    data = json.loads(raw_text)
    segments: list[TranscriptSegment] = []
    for event in data.get("events", []):
        segs = event.get("segs")
        if not segs:
            continue
        text = "".join(s.get("utf8", "") for s in segs).strip()
        text = re.sub(r"\s+", " ", text)
        if not text:
            continue
        start_ms = float(event.get("tStartMs", 0))
        dur_ms = float(event.get("dDurationMs", 0))
        segments.append(
            TranscriptSegment(
                text=text,
                start=start_ms / 1000.0,
                duration=dur_ms / 1000.0,
            )
        )
    return segments


def _parse_srv1_subtitles(raw_text: str) -> list[TranscriptSegment]:
    root = ET.fromstring(raw_text)
    segments: list[TranscriptSegment] = []
    for elem in root.findall(".//text"):
        content = unescape("".join(elem.itertext())).strip()
        content = re.sub(r"\s+", " ", content)
        if not content:
            continue
        start = float(elem.attrib.get("start", 0.0))
        dur = float(elem.attrib.get("dur", 0.0))
        segments.append(TranscriptSegment(text=content, start=start, duration=dur))
    return segments


def _parse_vtt_subtitles(raw_text: str) -> list[TranscriptSegment]:
    segments: list[TranscriptSegment] = []
    blocks = re.split(r"\r?\n\r?\n", raw_text)
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        ts_idx = next(
            (i for i, line in enumerate(lines) if "-->" in line),
            None,
        )
        if ts_idx is None:
            continue
        match = _VTT_TIMESTAMP_RE.search(lines[ts_idx])
        if not match:
            continue
        sh, sm, ss, sms, eh, em, es, ems = match.groups()
        start = int(sh or 0) * 3600 + int(sm) * 60 + int(ss) + int(sms) / 1000.0
        end = int(eh or 0) * 3600 + int(em) * 60 + int(es) + int(ems) / 1000.0
        raw_caption = " ".join(lines[ts_idx + 1 :])
        clean_caption = unescape(_TAG_RE.sub("", raw_caption)).strip()
        clean_caption = re.sub(r"\s+", " ", clean_caption)
        if not clean_caption:
            continue
        if segments and segments[-1].text == clean_caption:
            continue
        segments.append(
            TranscriptSegment(
                text=clean_caption,
                start=start,
                duration=max(0.0, end - start),
            )
        )
    return segments


def _trusted_caption_url(url: str) -> bool:
    parsed = urlparse(url)
    return (
        parsed.scheme == "https"
        and parsed.hostname in _YOUTUBE_HOSTS
        and not parsed.username
        and not parsed.password
        and parsed.port in (None, 443)
    )


class _CaptionRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not _trusted_caption_url(newurl):
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _fetch_transcript_via_ytdlp(
    video_id: str,
    ydl_factory: Callable[[dict[str, Any]], Any] | None = None,
) -> TranscriptResult | None:
    """Fallback subtitle extractor via yt-dlp when youtube-transcript-api is blocked."""
    url = f"https://www.youtube.com/watch?v={video_id}"
    ydl_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "logger": _QuietExtractor(),
        "socket_timeout": 15,
        "retries": 2,
        "extractor_retries": 2,
        "skip_download": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "ignoreerrors": True,
    }
    factory = ydl_factory or yt_dlp.YoutubeDL
    try:
        with factory(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)
    except Exception as exc:  # noqa: BLE001 -- optional extractor fallback
        logger.debug("YouTube caption fallback failed (%s).", type(exc).__name__)
        return None

    if not info or not isinstance(info, dict):
        return None

    subtitles = info.get("subtitles") or {}
    auto_captions = info.get("automatic_captions") or {}

    candidates: list[tuple[tuple[int, str], str, bool, list[dict[str, Any]]]] = []
    for lang, tracks in subtitles.items():
        if isinstance(tracks, list) and tracks:
            candidates.append((_language_priority(lang, False), lang, False, tracks))
    for lang, tracks in auto_captions.items():
        if isinstance(tracks, list) and tracks:
            candidates.append((_language_priority(lang, True), lang, True, tracks))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0])
    preferred_exts = ("json3", "srv1", "vtt")

    for _, lang, is_generated, tracks in candidates:
        ordered_tracks = sorted(
            tracks,
            key=lambda t: (
                preferred_exts.index(t.get("ext", ""))
                if t.get("ext") in preferred_exts
                else len(preferred_exts)
            ),
        )
        for track in ordered_tracks:
            ext = track.get("ext")
            track_url = track.get("url")
            if (
                ext not in preferred_exts
                or not isinstance(track_url, str)
                or not _trusted_caption_url(track_url)
            ):
                continue
            try:
                req = urllib.request.Request(
                    track_url,
                    headers={"User-Agent": "Mozilla/5.0"},
                )
                with urllib.request.build_opener(_CaptionRedirect()).open(
                    req, timeout=15
                ) as resp:
                    raw = resp.read(4_000_001)
                if len(raw) > 4_000_000:
                    continue
                payload = raw.decode("utf-8", errors="replace")

                if ext == "json3":
                    segments = _parse_json3_subtitles(payload)
                elif ext == "srv1":
                    segments = _parse_srv1_subtitles(payload)
                else:
                    segments = _parse_vtt_subtitles(payload)

                if segments:
                    return TranscriptResult(
                        video_id=video_id,
                        language_code=lang,
                        is_generated=is_generated,
                        segments=segments,
                    )
            except Exception as exc:  # noqa: BLE001 -- try the next optional caption track
                logger.debug("YouTube caption track failed (%s).", type(exc).__name__)
                continue

    return None


def fetch_transcript(
    video_id: str,
    max_retries: int = 3,
    base_delay: float = 1.5,
    api: Any | None = None,
    api_factory: Callable[[], Any] = _transcript_client,
    sleep_fn: Callable[[float], None] = time.sleep,
    enable_ytdlp_fallback: bool = True,
    ydl_factory: Callable[[dict[str, Any]], Any] | None = None,
) -> TranscriptResult:
    """Fetch the preferred transcript for a video with session reuse, backoff, and yt-dlp fallback."""
    client = api if api is not None else api_factory()
    last_rate_error: Exception | None = None

    for attempt in range(max_retries + 1):
        try:
            transcript_list = client.list(video_id)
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
        except PoTokenRequired as exc:
            last_rate_error = exc
            break
        except CouldNotRetrieveTranscript as exc:
            raise TranscriptSkippedError(_reason_for_transcript_error(exc)) from exc
        except Exception as exc:
            logger.warning(
                "Unexpected transcript error for video_id=%s: %s",
                video_id,
                type(exc).__name__,
            )
            raise TranscriptSkippedError(
                f"Transcript error: {type(exc).__name__}", retryable=True
            ) from exc

    if enable_ytdlp_fallback:
        logger.info("Attempting yt-dlp subtitle fallback for video_id=%s", video_id)
        fallback_result = _fetch_transcript_via_ytdlp(video_id, ydl_factory=ydl_factory)
        if fallback_result is not None:
            return fallback_result

    raise TranscriptSkippedError(
        f"YouTube rate limited / blocked ({type(last_rate_error).__name__})",
        retryable=True,
    )


def fetch_url_transcripts(
    url: str,
    max_videos: int = 50,
    prefer_single_video: bool = True,
    inter_video_delay: tuple[float, float] = (1.0, 2.2),
    api: Any | None = None,
    api_factory: Callable[[], Any] = _transcript_client,
    ydl_factory: Callable[[dict[str, Any]], Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[PlaylistMetadata, list[VideoTranscriptOutcome]]:
    """End-to-end helper: parse URL, list video(s), and fetch transcripts with session reuse & pacing."""
    parsed = parse_youtube_url(url, prefer_single_video=prefer_single_video)
    playlist = list_playlist_videos(
        parsed,
        max_videos=max_videos,
        ydl_factory=ydl_factory,
    )
    shared_api = api if api is not None else api_factory()
    outcomes: list[VideoTranscriptOutcome] = []

    for idx, video in enumerate(playlist.videos):
        if video.unavailable_reason:
            outcomes.append(
                VideoTranscriptOutcome(
                    video=video,
                    transcript=None,
                    skip_reason=video.unavailable_reason,
                )
            )
            continue

        if idx > 0 and inter_video_delay[1] > 0:
            sleep_fn(random.uniform(inter_video_delay[0], inter_video_delay[1]))

        try:
            transcript = fetch_transcript(
                video.video_id,
                api=shared_api,
                api_factory=api_factory,
                sleep_fn=sleep_fn,
                ydl_factory=ydl_factory,
            )
            outcomes.append(VideoTranscriptOutcome(video=video, transcript=transcript))
        except TranscriptSkippedError as exc:
            logger.warning(
                "Skipped video_id=%s (%s): %s",
                video.video_id,
                video.title,
                exc.reason,
            )
            outcomes.append(
                VideoTranscriptOutcome(
                    video=video,
                    transcript=None,
                    skip_reason=exc.reason,
                )
            )

    return playlist, outcomes
