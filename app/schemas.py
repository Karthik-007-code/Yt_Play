from typing import Literal

from pydantic import BaseModel, Field, field_validator


class HealthResponse(BaseModel):
    status: str
    keys_configured: dict[str, bool]


class IngestRequest(BaseModel):
    url: str = Field(..., min_length=10, max_length=2048)
    force: bool = False
    max_videos: int | None = Field(default=None, ge=1, le=500)

    @field_validator("url")
    @classmethod
    def strip_url(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("URL must not be empty.")
        return cleaned


class IngestResponse(BaseModel):
    job_id: str
    playlist_id: str


class SkippedVideo(BaseModel):
    video_id: str
    title: str
    reason: str


class VideoProgress(BaseModel):
    video_id: str
    title: str
    status: Literal["pending", "processing", "indexed", "skipped", "failed"]
    reason: str | None = None
    chunks_count: int = 0
    language: str | None = None
    error_code: str | None = None
    stage: str | None = None
    retryable: bool = False
    previous_captions_available: bool = False


class JobStatusResponse(BaseModel):
    job_id: str
    playlist_id: str
    playlist_title: str | None = None
    status: Literal["queued", "running", "done", "failed", "cancelled"]
    total_videos: int = 0
    processed: int = 0
    indexed: int = 0
    skipped: list[SkippedVideo] = Field(default_factory=list)
    videos: list[VideoProgress] = Field(default_factory=list)
    error: str | None = None
    error_code: str | None = None
    created_at: float | None = None
    started_at: float | None = None
    updated_at: float | None = None
    completed_at: float | None = None
    expires_at: float | None = None


class PlaylistSummary(BaseModel):
    playlist_id: str
    playlist_title: str
    video_count: int
    chunk_count: int
    thumbnail: str | None = None


class PlaylistVideo(BaseModel):
    video_id: str
    video_title: str
    channel: str | None = None
    duration: float | None = None
    language: str | None = None
    chunk_count: int = 0
    video_url: str
    thumbnail: str | None = None
    transcript_status: Literal["pending", "ready", "unavailable", "error"] = "pending"
    transcript_note: str | None = None
    transcript_retryable: bool | None = None


class AccountCredentials(BaseModel):
    username: str = Field(min_length=3, max_length=32, pattern=r"^[A-Za-z0-9._-]+$")
    password: str = Field(min_length=12, max_length=128)


class AccountResponse(BaseModel):
    username: str


class DeletePlaylistResponse(BaseModel):
    playlist_id: str
    deleted: bool


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    playlist_id: str = Field(..., min_length=1, max_length=200)
    question: str = Field(..., min_length=1, max_length=10000)
    video_id: str | None = Field(default=None, max_length=64)
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)
    top_k: int = Field(default=6, ge=1, le=20)
    stream: bool = False

    @field_validator("question")
    @classmethod
    def clean_question(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Question must not be empty.")
        return cleaned


class SourceCitation(BaseModel):
    id: str
    video_id: str
    video_title: str
    start_seconds: float
    end_seconds: float
    timestamp_label: str
    deep_link: str
    text_snippet: str
    score: float
    cited: bool = True


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    rewritten_question: str | None = None
    found: bool = True
