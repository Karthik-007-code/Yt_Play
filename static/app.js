const state = {
  playlists: [],
  activePlaylistId: "",
  videos: [],
  history: [],
  activeJobId: null,
  pollTimer: null,
  username: "",
  sessionRevision: 0,
  chatRevision: 0,
  playlistRevision: 0,
  authMode: "login",
  videosLoading: false,
  currentVideoId: null,
  isBusy: false,
  ingestRetry: null,
  acceptedIngest: null,
  retryCaptionRequest: null,
  retryTimers: new Map(),
};

const els = {
  main: document.getElementById("main-content"),
  skipWorkspace: document.getElementById("skip-workspace"),
  authGate: document.getElementById("auth-gate"),
  authForm: document.getElementById("auth-form"),
  authHeading: document.getElementById("auth-heading"),
  authUsername: document.getElementById("auth-username"),
  authPassword: document.getElementById("auth-password"),
  authPasswordHelp: document.getElementById("auth-password-help"),
  authSubmit: document.getElementById("auth-submit"),
  authSwitch: document.getElementById("auth-switch"),
  authError: document.getElementById("auth-error"),
  sessionNotice: document.getElementById("session-notice"),
  accountName: document.getElementById("account-name"),
  logoutBtn: document.getElementById("logout-btn"),
  player: document.getElementById("yt-player"),
  playerFallback: document.getElementById("player-fallback"),
  watchYouTube: document.getElementById("watch-youtube"),
  emptyTitle: document.querySelector("#chat-empty-state .empty-title"),
  healthStatus: document.getElementById("health-status"),
  usage: document.getElementById("daily-usage"),
  ingestForm: document.getElementById("ingest-form"),
  playlistUrl: document.getElementById("playlist-url"),
  forceIngest: document.getElementById("force-ingest"),
  ingestBtn: document.getElementById("ingest-btn"),
  retryCaptions: document.getElementById("retry-captions"),
  urlError: document.getElementById("url-error"),
  progressCard: document.getElementById("ingest-progress-card"),
  statusLabel: document.getElementById("ingest-status-label"),
  ingestCounts: document.getElementById("ingest-counts"),
  progressBar: document.getElementById("ingest-progress-bar"),
  ingestWarning: document.getElementById("ingest-warning"),
  ingestError: document.getElementById("ingest-error"),
  ingestVideoList: document.getElementById("ingest-video-list"),
  playlistSelect: document.getElementById("playlist-select"),
  deletePlaylistBtn: document.getElementById("delete-playlist-btn"),
  videoFilter: document.getElementById("video-filter"),
  chatMessages: document.getElementById("chat-messages"),
  chatEmptyState: document.getElementById("chat-empty-state"),
  chatForm: document.getElementById("chat-form"),
  chatInput: document.getElementById("chat-input"),
  chatSendBtn: document.getElementById("chat-send-btn"),
  clearChatBtn: document.getElementById("clear-chat-btn"),
  nowPlayingTitle: document.getElementById("now-playing-title"),
  nowPlayingTime: document.getElementById("now-playing-time"),
  playerPlaceholder: document.getElementById("player-placeholder"),
  videosList: document.getElementById("playlist-videos-list"),
  videosCount: document.getElementById("videos-count"),
  deleteDialog: document.getElementById("confirm-delete-dialog"),
};

function formatTime(seconds) {
  const total = Math.max(0, Math.floor(Number(seconds) || 0));
  const hrs = Math.floor(total / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  const pad = (n) => String(n).padStart(2, "0");
  return hrs > 0 ? `${hrs}:${pad(mins)}:${pad(secs)}` : `${pad(mins)}:${pad(secs)}`;
}

const validVideoId = (value) => /^[A-Za-z0-9_-]{11}$/.test(value || "");

function parseYouTubeLink(value) {
  try {
    const link = new URL(value);
    if (!["https:", "http:"].includes(link.protocol) || link.username || link.password || link.port) return null;
    const host = link.hostname;
    const youtube = ["youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"].includes(host);
    const shortLink = ["youtu.be", "www.youtu.be"].includes(host);
    if (!youtube && !shortLink) return null;
    const path = link.pathname.split("/").filter(Boolean);
    const rawId = shortLink
      ? path[0]
      : path[0] === "watch"
        ? link.searchParams.get("v")
        : ["shorts", "live", "embed", "v"].includes(path[0])
          ? path[1]
          : null;
    const videoId = validVideoId(rawId) ? rawId : null;
    return videoId || (youtube && link.searchParams.get("list")) ? { videoId } : null;
  } catch {
    return null;
  }
}

function resetPlayer() {
  state.currentVideoId = null;
  els.player.replaceChildren();
  els.playerPlaceholder.hidden = false;
  els.playerFallback.hidden = true;
  els.watchYouTube.removeAttribute("href");
  els.nowPlayingTitle.textContent = "Video Player";
  els.nowPlayingTime.hidden = true;
}

function playVideoAt(videoId, seconds = 0, title = "") {
  if (!validVideoId(videoId) || !state.username) return;
  const startSec = Math.max(0, Math.floor(Number(seconds) || 0));
  state.currentVideoId = videoId;
  const videoTitle = title || "YouTube video";

  els.playerPlaceholder.hidden = true;
  els.nowPlayingTitle.textContent = videoTitle;
  els.nowPlayingTime.textContent = formatTime(startSec);
  els.nowPlayingTime.hidden = false;
  const watch = new URL("https://www.youtube.com/watch");
  watch.searchParams.set("v", videoId);
  if (startSec) watch.searchParams.set("t", startSec);
  els.watchYouTube.href = watch.toString();
  els.playerFallback.hidden = false;

  document.querySelectorAll(".video-item-btn").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.videoId === videoId);
  });

  // The player is created on click and does not wait for captions or the IFrame API.
  const embed = new URL(`https://www.youtube-nocookie.com/embed/${videoId}`);
  embed.search = new URLSearchParams({ autoplay: "1", playsinline: "1", rel: "0", start: String(startSec) });
  const frame = document.createElement("iframe");
  frame.title = videoTitle;
  frame.src = embed.toString();
  frame.allow = "autoplay; encrypted-media; picture-in-picture; fullscreen";
  frame.referrerPolicy = "strict-origin-when-cross-origin";
  frame.allowFullscreen = true;
  els.player.replaceChildren(frame);

  if (window.matchMedia("(max-width: 960px)").matches) {
    const card = els.player.closest(".player-card");
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    card.scrollIntoView({ block: "nearest", behavior: reducedMotion ? "instant" : "smooth" });
  }
}

async function fetchJson(url, options = {}) {
  const authenticatedAtRequest = state.username;
  const sessionRevision = state.sessionRevision;
  const res = await fetch(url, { ...options, credentials: "same-origin" });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    if (res.status === 401 && authenticatedAtRequest && sessionRevision === state.sessionRevision) {
      showSignIn("Your session ended. Sign in again to continue.");
    }
    const detail = typeof data.detail === "string" ? data.detail : data.detail?.[0]?.msg;
    const error = new Error(data.error?.message || detail || `Request failed (${res.status})`);
    error.code = data.error?.code;
    error.retrySeconds = Number(res.headers.get("Retry-After")) || 0;
    error.health = data.checks;
    error.status = res.status;
    throw error;
  }
  return data;
}

function showRetry(error, element, fallback = error.message) {
  clearTimeout(state.retryTimers.get(element));
  state.retryTimers.delete(element);
  element.textContent = fallback;
  if (error.code !== "RATE_LIMIT_EXCEEDED" || error.retrySeconds <= 0) return;
  const deadline = Date.now() + error.retrySeconds * 1000;
  const update = () => {
    const seconds = Math.max(0, Math.ceil((deadline - Date.now()) / 1000));
    element.textContent = seconds
      ? `You're sending requests too quickly. Please try again in ${seconds} seconds.`
      : "You can try again now.";
    if (seconds) state.retryTimers.set(element, setTimeout(update, 1000));
    else state.retryTimers.delete(element);
  };
  update();
}

async function refreshUsage() {
  const revision = state.sessionRevision;
  try {
    const usage = await fetchJson("/api/usage");
    if (revision !== state.sessionRevision) return;
    const chat = usage.chat_requests;
    const jobs = usage.ingestion_jobs;
    const videos = usage.submitted_videos;
    els.usage.textContent = `Today: ${chat.used} of ${chat.limit} questions used · ${jobs.remaining} imports and ${videos.remaining} videos left`;
    els.usage.hidden = false;
  } catch {
    if (revision === state.sessionRevision) els.usage.hidden = true;
  }
}

function randomRetryKey() {
  return Array.from(crypto.getRandomValues(new Uint8Array(16)),
    (byte) => byte.toString(16).padStart(2, "0")).join("");
}

function setAuthMode(mode) {
  state.authMode = mode;
  const signup = mode === "signup";
  els.authHeading.textContent = signup ? "Create your workspace" : "Sign in to PlayTube";
  els.authSubmit.textContent = signup ? "Create account" : "Sign in";
  els.authSwitch.textContent = signup ? "Already have an account? Sign in" : "Create an account";
  els.authUsername.pattern = "[A-Za-z0-9._\\-]{3,32}";
  els.authUsername.title = "3–32 letters, numbers, periods, underscores, or hyphens";
  els.authPassword.autocomplete = signup ? "new-password" : "current-password";
  els.authPassword.minLength = signup ? 12 : 0;
  els.authPasswordHelp.hidden = !signup;
  els.authError.hidden = true;
}

function showSignIn(notice = "") {
  state.username = "";
  state.sessionRevision += 1;
  state.playlistRevision += 1;
  state.activeJobId = null;
  state.ingestRetry = null;
  state.acceptedIngest = null;
  state.retryCaptionRequest = null;
  for (const timer of state.retryTimers.values()) clearTimeout(timer);
  state.retryTimers.clear();
  els.usage.hidden = true;
  clearTimeout(state.pollTimer);
  state.playlists = [];
  state.activePlaylistId = "";
  state.videos = [];
  state.videosLoading = false;
  clearChat();
  resetPlayer();
  renderPlaylistDropdown();
  els.main.hidden = true;
  els.skipWorkspace.hidden = true;
  els.accountName.hidden = true;
  els.accountName.textContent = "";
  els.logoutBtn.hidden = true;
  els.progressCard.hidden = true;
  els.retryCaptions.hidden = true;
  els.ingestVideoList.replaceChildren();
  els.playlistUrl.value = "";
  els.forceIngest.checked = false;
  els.ingestBtn.disabled = false;
  showUrlError("");
  els.authForm.reset();
  els.authGate.hidden = false;
  els.authForm.hidden = false;
  els.sessionNotice.textContent = notice;
  els.sessionNotice.hidden = !notice;
  setAuthMode("login");
}

async function openWorkspace(user) {
  state.sessionRevision += 1;
  state.username = user.username;
  els.authForm.reset();
  els.authGate.hidden = true;
  els.main.hidden = false;
  els.skipWorkspace.hidden = false;
  els.accountName.textContent = user.username;
  els.accountName.hidden = false;
  els.logoutBtn.hidden = false;
  await Promise.all([loadPlaylists(), refreshUsage()]);
}

async function restoreSession() {
  try {
    const user = await fetchJson("/api/auth/me", { cache: "no-store" });
    await openWorkspace(user);
  } catch (err) {
    showSignIn(err.status === 401 ? "" : "Couldn’t check your session. Please try signing in.");
  }
}

async function handleAuth(event) {
  event.preventDefault();
  const mode = state.authMode;
  els.authSubmit.disabled = true;
  els.authSwitch.disabled = true;
  els.authError.hidden = true;
  try {
    const user = await fetchJson(`/api/auth/${mode}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        username: els.authUsername.value.trim(),
        password: els.authPassword.value,
      }),
    });
    await openWorkspace(user);
    els.main.focus();
  } catch (err) {
    showRetry(err, els.authError);
    els.authError.hidden = false;
  } finally {
    els.authSubmit.disabled = false;
    els.authSwitch.disabled = false;
  }
}

async function handleLogout() {
  els.logoutBtn.disabled = true;
  try {
    await fetchJson("/api/auth/logout", { method: "POST" });
    showSignIn();
    els.authUsername.focus();
  } catch (err) {
    if (state.username) showUrlError(`Couldn’t sign out: ${err.message}`);
  } finally {
    els.logoutBtn.disabled = false;
  }
}

async function checkHealth() {
  const label = els.healthStatus.querySelector("span:last-child");
  try {
    await fetchJson("/api/health/live");
  } catch {
    els.healthStatus.className = "health-pill is-error";
    label.textContent = "PlayTube unavailable";
    return;
  }
  try {
    await fetchJson("/api/health/ready");
    els.healthStatus.className = "health-pill is-ok";
    label.textContent = "Library and search ready";
  } catch (error) {
    els.healthStatus.className = "health-pill is-error";
    if (error.health?.sqlite && error.health.sqlite !== "verified") {
      label.textContent = "Workspaces temporarily unavailable";
    } else if (error.health?.gemini === "missing" || error.health?.groq === "missing") {
      label.textContent = "Caption tools not configured";
    } else {
      label.textContent = "Caption search temporarily unavailable";
    }
  }
}

async function loadPlaylists(selectPlaylistId = null) {
  const revision = state.sessionRevision;
  if (!state.username) return;
  try {
    const playlists = await fetchJson("/api/playlists");
    if (revision !== state.sessionRevision) return;
    state.playlists = playlists;
    await renderPlaylistDropdown(selectPlaylistId);
  } catch (err) {
    if (revision === state.sessionRevision) showUrlError(err.message);
  }
}

function renderPlaylistDropdown(preferredId = null) {
  els.playlistSelect.replaceChildren();
  if (!state.playlists.length) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "Nothing saved yet";
    els.playlistSelect.append(opt);
    return setActivePlaylist("");
  }

  for (const pl of state.playlists) {
    const opt = document.createElement("option");
    opt.value = pl.playlist_id;
    opt.textContent = `${pl.playlist_title} · ${pl.video_count} video${pl.video_count === 1 ? "" : "s"}`;
    els.playlistSelect.append(opt);
  }

  const targetId =
    preferredId && state.playlists.some((p) => p.playlist_id === preferredId)
      ? preferredId
      : state.playlists.some((p) => p.playlist_id === state.activePlaylistId)
        ? state.activePlaylistId
        : state.playlists[0].playlist_id;

  els.playlistSelect.value = targetId;
  return setActivePlaylist(targetId);
}

function searchable(video) {
  return video.transcript_status === "ready" && video.chunk_count > 0;
}

function canAsk() {
  if (!state.username || state.videosLoading || !state.activePlaylistId) return false;
  const videoId = els.videoFilter.value;
  return state.videos.some((video) => (!videoId || video.video_id === videoId) && searchable(video));
}

function captionRetryRequest() {
  if (state.retryCaptionRequest) return state.retryCaptionRequest;
  if (!state.videos.some((video) => video.transcript_status === "error" &&
      video.transcript_retryable !== false)) return null;
  const playlistId = state.activePlaylistId;
  if (!playlistId) return null;
  const url = playlistId.startsWith("video:")
    ? `https://www.youtube.com/watch?v=${encodeURIComponent(playlistId.slice(6))}`
    : `https://www.youtube.com/playlist?list=${encodeURIComponent(playlistId)}`;
  return { url, force: false };
}

function refreshCaptionRetry() {
  els.retryCaptions.hidden = !captionRetryRequest();
  els.retryCaptions.disabled = els.ingestBtn.disabled;
}

function refreshChatControls() {
  const enabled = canAsk();
  els.chatInput.disabled = !enabled;
  els.chatSendBtn.disabled = !enabled || state.isBusy;
  document.querySelectorAll(".sample-chip").forEach((chip) => { chip.disabled = !enabled; });
  const videoId = els.videoFilter.value;
  const selected = state.videos.filter((video) => !videoId || video.video_id === videoId);
  let message = "Add or select a video or playlist to ask questions.";
  if (enabled) message = "What would you like to know?";
  else if (state.videosLoading || selected.some((video) => video.transcript_status === "pending")) {
    message = "Checking available captions…";
  } else if (selected.some((video) => video.transcript_status === "error")) {
    message = "Captions couldn’t be prepared. You can retry or keep watching.";
  } else if (state.activePlaylistId) {
    message = "No captions are available for questions. You can still watch these videos.";
  }
  els.emptyTitle.textContent = message;
  refreshCaptionRetry();
}

async function setActivePlaylist(playlistId) {
  if (playlistId !== state.activePlaylistId) clearChat();
  const revision = ++state.playlistRevision;
  state.activePlaylistId = playlistId;
  state.videosLoading = Boolean(playlistId);
  state.videos = [];
  els.deletePlaylistBtn.disabled = !playlistId;
  els.videoFilter.disabled = true;
  renderVideos();

  if (!playlistId) return;

  try {
    const videos = await fetchJson(`/api/playlists/${encodeURIComponent(playlistId)}/videos`);
    if (revision !== state.playlistRevision) return;
    state.videos = videos;
  } catch (err) {
    if (revision === state.playlistRevision) showUrlError(err.message);
  } finally {
    if (revision === state.playlistRevision) {
      state.videosLoading = false;
      renderVideos();
    }
  }
}

function thumbnailFor(video) {
  try {
    const thumbnail = new URL(video.thumbnail);
    if (thumbnail.protocol === "https:" &&
        /(^|\.)ytimg\.com$/.test(thumbnail.hostname) &&
        !thumbnail.username && !thumbnail.password) {
      return thumbnail.href;
    }
  } catch {
    // Missing or malformed metadata uses YouTube's standard thumbnail.
  }
  return `https://i.ytimg.com/vi/${encodeURIComponent(video.video_id)}/hqdefault.jpg`;
}

function renderVideos() {
  els.videoFilter.replaceChildren();
  const allOpt = document.createElement("option");
  allOpt.value = "";
  allOpt.textContent = "All videos in playlist";
  els.videoFilter.append(allOpt);

  els.videosList.replaceChildren();
  els.videosCount.textContent = `${state.videos.length} video${state.videos.length === 1 ? "" : "s"}`;

  if (!state.videos.length) {
    const li = document.createElement("li");
    li.className = "video-empty muted";
    li.textContent = state.videosLoading
      ? "Loading videos…"
      : state.activePlaylistId
        ? "No videos loaded for this item."
        : "No video or playlist selected.";
    els.videosList.append(li);
    els.videoFilter.disabled = true;
    refreshChatControls();
    return;
  }

  for (const vid of state.videos) {
    if (searchable(vid)) {
      const opt = document.createElement("option");
      opt.value = vid.video_id;
      opt.textContent = vid.video_title;
      els.videoFilter.append(opt);
    }

    const li = document.createElement("li");
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "video-item-btn";
    btn.dataset.videoId = vid.video_id;
    if (state.currentVideoId === vid.video_id) {
      btn.classList.add("is-active");
    }
    btn.addEventListener("click", () => {
      playVideoAt(vid.video_id, 0, vid.video_title);
    });

    const img = document.createElement("img");
    img.className = "video-thumb";
    img.referrerPolicy = "no-referrer";
    img.src = thumbnailFor(vid);
    img.alt = "";
    img.loading = "lazy";
    img.width = 84;
    img.height = 48;

    const info = document.createElement("span");
    info.className = "video-info";

    const titleEl = document.createElement("span");
    titleEl.className = "video-info-title";
    titleEl.textContent = vid.video_title;

    const metaParts = [];
    if (vid.channel) metaParts.push(vid.channel);
    if (vid.duration != null) metaParts.push(formatTime(vid.duration));
    if (vid.language) metaParts.push(vid.language);
    const captions = searchable(vid)
      ? "Captions ready"
      : vid.transcript_status === "pending"
        ? "Checking captions"
        : vid.transcript_status === "error"
          ? "Captions couldn’t be prepared"
          : "Watch only · No captions available";
    metaParts.push(captions);

    const metaEl = document.createElement("span");
    metaEl.className = "video-info-meta";
    metaEl.textContent = metaParts.join(" · ");

    info.append(titleEl, metaEl);
    btn.append(img, info);
    li.append(btn);
    els.videosList.append(li);
  }
  els.videoFilter.disabled = els.videoFilter.options.length < 2;
  refreshChatControls();
}

function showUrlError(msg) {
  if (!msg) {
    els.urlError.hidden = true;
    els.urlError.textContent = "";
  } else {
    els.urlError.hidden = false;
    els.urlError.textContent = msg;
  }
}

async function handleIngestSubmit(event) {
  event.preventDefault();
  await submitIngest({ url: els.playlistUrl.value.trim(), force: els.forceIngest.checked });
}

async function submitIngest({ url, force }) {
  if (els.ingestBtn.disabled) return;
  showUrlError("");
  clearTimeout(state.retryTimers.get(els.urlError));

  const parsed = parseYouTubeLink(url);
  if (!parsed || !state.username) {
    showUrlError("Please enter a valid YouTube video or playlist link.");
    return;
  }

  if (parsed.videoId) playVideoAt(parsed.videoId);
  const revision = state.sessionRevision;
  const body = JSON.stringify({ url, force });
  if (state.ingestRetry?.body !== body) state.ingestRetry = { body, key: randomRetryKey() };
  els.ingestBtn.disabled = true;
  els.retryCaptions.disabled = true;
  try {
    const data = await fetchJson("/api/playlists/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json", "Idempotency-Key": state.ingestRetry.key },
      body,
    });
    if (revision !== state.sessionRevision) return;
    state.ingestRetry = null;
    state.acceptedIngest = { url, force };
    state.activeJobId = data.job_id;
    void refreshUsage();
    startPollingJob(data.job_id, data.playlist_id);
  } catch (err) {
    if (revision !== state.sessionRevision) return;
    if (err.status && err.status < 500 && err.status !== 429) state.ingestRetry = null;
    els.urlError.hidden = false;
    showRetry(err, els.urlError, !err.status && parsed.videoId
      ? "Couldn’t confirm the save. You can retry or keep watching the video."
      : err.message);
    void refreshUsage();
    els.ingestBtn.disabled = false;
    els.retryCaptions.disabled = false;
  }
}

function startPollingJob(jobId, playlistId) {
  if (state.pollTimer) {
    clearTimeout(state.pollTimer);
  }

  els.progressCard.hidden = false;
  els.ingestWarning.hidden = true;
  els.ingestError.hidden = true;
  els.retryCaptions.hidden = true;
  els.statusLabel.textContent = "Getting your videos…";
  els.ingestVideoList.replaceChildren();
  els.ingestCounts.textContent = "0 / 0";
  els.progressBar.value = 0;

  const poll = async () => {
    try {
      const job = await fetchJson(`/api/jobs/${encodeURIComponent(jobId)}`);
      if (jobId !== state.activeJobId) return;
      clearTimeout(state.retryTimers.get(els.ingestError));
      els.ingestError.hidden = true;
      renderJobProgress(job);

      if (job.status === "queued" || job.status === "running") {
        state.pollTimer = setTimeout(poll, 1200);
      } else {
        els.ingestBtn.disabled = false;
        refreshCaptionRetry();
        const refreshes = [loadPlaylists(playlistId), refreshUsage(), checkHealth()];
        await Promise.all(refreshes);
      }
    } catch (err) {
      if (jobId !== state.activeJobId) return;
      els.ingestError.hidden = false;
      showRetry(err, els.ingestError);
      if (err.status === 429 || err.status === 503 || !err.status) {
        state.pollTimer = setTimeout(poll, Math.max(3, err.retrySeconds) * 1000);
      } else {
        els.ingestBtn.disabled = false;
      }
    }
  };

  poll();
}

function renderJobProgress(job) {
  const total = job.total_videos || 0;
  const processed = job.processed || 0;
  const pct = total > 0 ? Math.round((processed / total) * 100) : 0;

  els.progressBar.value = job.status === "done" ? 100 : pct;
  els.ingestCounts.textContent = total ? `${processed} of ${total} checked` : "";
  const labels = { queued: "Getting your videos…", running: "Checking captions…", done: "Finished checking captions", failed: "Import needs attention", cancelled: "Import stopped" };
  const titlePart = job.playlist_title ? ` · ${job.playlist_title}` : "";
  els.statusLabel.textContent = `${labels[job.status] || "Checking captions…"}${titlePart}`;

  if (job.error) {
    els.ingestError.hidden = false;
    els.ingestError.textContent = job.error;
  }

  const videos = job.videos || [];
  const terminal = ["done", "failed", "cancelled"].includes(job.status);
  const retryable = terminal && videos.some((video) => video.retryable);
  state.retryCaptionRequest = retryable ? state.acceptedIngest : null;
  refreshCaptionRetry();
  const failed = videos.find((video) => video.status === "failed");
  if (terminal && !job.error && failed) {
    els.ingestError.hidden = false;
    els.ingestError.textContent = failed.reason;
  }
  const skipped = videos.filter((video) => video.status === "skipped" && !video.previous_captions_available);
  els.ingestWarning.hidden = skipped.length === 0;
  if (skipped.length) {
    els.ingestWarning.textContent = skipped.length === 1
      ? "One video has no captions ready for questions. You can still try playing it."
      : `${skipped.length} videos have no captions ready for questions. You can still try playing them.`;
  }

  const labelsByVideo = {
    pending: "Waiting to check captions", processing: "Checking captions…", indexed: "Captions ready",
    skipped: "Captions unavailable", failed: "Captions couldn’t be prepared",
  };
  els.ingestVideoList.replaceChildren();
  for (const video of videos) {
    const li = document.createElement("li");
    li.textContent = `${video.title} · ${video.reason || labelsByVideo[video.status] || "Checking captions…"}`;
    if (validVideoId(video.video_id)) {
      const play = document.createElement("button");
      play.type = "button";
      play.className = "btn btn-secondary btn-sm progress-play";
      play.textContent = "Play";
      play.setAttribute("aria-label", `Play ${video.title}`);
      play.addEventListener("click", () => playVideoAt(video.video_id, 0, video.title));
      li.append(" ", play);
    }
    els.ingestVideoList.append(li);
  }
}

// Safely convert plain text with minimal markdown (**bold**, lists, line breaks)
// and [S1] citations into DOM nodes without any innerHTML sink.
function appendInlineFormatted(parent, text, sourceMap) {
  const tokenRe = /(\*\*[^*]+\*\*|\[(?:S\d+(?:\s*,\s*S\d+)*)\])/g;
  let lastIndex = 0;
  let match;

  while ((match = tokenRe.exec(text)) !== null) {
    if (match.index > lastIndex) {
      parent.append(document.createTextNode(text.slice(lastIndex, match.index)));
    }
    const token = match[0];
    if (token.startsWith("**") && token.endsWith("**")) {
      const strong = document.createElement("strong");
      strong.textContent = token.slice(2, -2);
      parent.append(strong);
    } else if (token.startsWith("[") && token.endsWith("]")) {
      const ids = token.slice(1, -1).split(",").map((s) => s.trim());
      ids.forEach((sid, idx) => {
        if (idx > 0) parent.append(document.createTextNode(" "));
        const src = sourceMap.get(sid);
        if (src) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "inline-cite";
          btn.textContent = `${sid} · ${src.timestamp_label}`;
          btn.addEventListener("click", () => {
            playVideoAt(src.video_id, src.start_seconds, src.video_title);
          });
          parent.append(btn);
        } else {
          parent.append(document.createTextNode(`[${sid}]`));
        }
      });
    }
    lastIndex = tokenRe.lastIndex;
  }

  if (lastIndex < text.length) {
    parent.append(document.createTextNode(text.slice(lastIndex)));
  }
}

function renderSafeMarkdown(container, rawText, sources = []) {
  const sourceMap = new Map(sources.map((s) => [s.id, s]));
  const lines = String(rawText || "").replace(/\r\n/g, "\n").split("\n");
  let listEl = null;
  let listTag = null;
  let paragraphLines = [];

  const flushParagraph = () => {
    if (!paragraphLines.length) return;
    const p = document.createElement("p");
    paragraphLines.forEach((line, idx) => {
      if (idx > 0) p.append(document.createElement("br"));
      appendInlineFormatted(p, line, sourceMap);
    });
    container.append(p);
    paragraphLines = [];
  };

  const flushList = () => {
    if (listEl) {
      container.append(listEl);
      listEl = null;
      listTag = null;
    }
  };

  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    const ulMatch = trimmed.match(/^[-*•]\s+(.+)$/);
    const olMatch = trimmed.match(/^\d+[.)]\s+(.+)$/);

    if (ulMatch) {
      flushParagraph();
      if (listTag !== "ul") {
        flushList();
        listEl = document.createElement("ul");
        listTag = "ul";
      }
      const li = document.createElement("li");
      appendInlineFormatted(li, ulMatch[1], sourceMap);
      listEl.append(li);
    } else if (olMatch) {
      flushParagraph();
      if (listTag !== "ol") {
        flushList();
        listEl = document.createElement("ol");
        listTag = "ol";
      }
      const li = document.createElement("li");
      appendInlineFormatted(li, olMatch[1], sourceMap);
      listEl.append(li);
    } else if (!trimmed) {
      flushParagraph();
      flushList();
    } else {
      flushList();
      paragraphLines.push(trimmed);
    }
  }

  flushParagraph();
  flushList();
}

function appendMessage(role, content, options = {}) {
  els.chatEmptyState.hidden = true;

  const wrapper = document.createElement("article");
  wrapper.className = `message message-${role}`;
  if (options.found === false) {
    wrapper.classList.add("is-not-found");
  }

  const roleEl = document.createElement("div");
  roleEl.className = "message-role";
  roleEl.textContent = role === "user" ? "You" : "PlayTube";

  const bodyEl = document.createElement("div");
  bodyEl.className = "message-body";

  if (role === "user") {
    bodyEl.textContent = content;
  } else {
    renderSafeMarkdown(bodyEl, content, options.sources || []);
  }

  wrapper.append(roleEl, bodyEl);

  const sources = options.sources || [];
  if (role === "assistant" && sources.length > 0) {
    const bar = document.createElement("div");
    bar.className = "citations-bar";

    const chipRow = document.createElement("div");
    chipRow.className = "citation-chip-row";

    for (const src of sources) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = `citation-chip ${src.cited ? "is-cited" : ""}`;
      chip.addEventListener("click", () => {
        playVideoAt(src.video_id, src.start_seconds, src.video_title);
      });

      const idSpan = document.createElement("strong");
      idSpan.textContent = src.id;

      const titleSpan = document.createElement("span");
      titleSpan.className = "citation-chip-title";
      titleSpan.textContent = src.video_title;

      const tsSpan = document.createElement("span");
      tsSpan.textContent = `— ${src.timestamp_label}`;

      chip.append(idSpan, titleSpan, tsSpan);
      chipRow.append(chip);
    }

    const details = document.createElement("details");
    details.className = "snippet-details";
    const summary = document.createElement("summary");
    summary.textContent = `View ${sources.length} transcript excerpt${sources.length === 1 ? "" : "s"}`;
    details.append(summary);

    const list = document.createElement("ul");
    list.className = "snippet-list";
    for (const src of sources) {
      const item = document.createElement("li");
      item.className = "snippet-item";

      const head = document.createElement("div");
      head.className = "snippet-item-head";

      const labelBtn = document.createElement("button");
      labelBtn.type = "button";
      labelBtn.className = "inline-cite";
      labelBtn.textContent = `${src.id} · ${src.video_title} (${src.timestamp_label})`;
      labelBtn.addEventListener("click", () => {
        playVideoAt(src.video_id, src.start_seconds, src.video_title);
      });

      const snippetP = document.createElement("p");
      snippetP.style.margin = "0.2rem 0 0";
      snippetP.textContent = src.text_snippet;

      head.append(labelBtn);
      item.append(head, snippetP);
      list.append(item);
    }

    details.append(list);
    bar.append(chipRow, details);
    wrapper.append(bar);
  }

  els.chatMessages.append(wrapper);
  els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
  return wrapper;
}

async function handleChatSubmit(event) {
  event.preventDefault();
  if (state.isBusy || !canAsk()) return;

  const question = els.chatInput.value.trim();
  if (!question) return;

  state.isBusy = true;
  const revision = state.chatRevision;
  refreshChatControls();
  els.chatInput.value = "";

  appendMessage("user", question);
  const loadingMsg = appendMessage("assistant", "Searching transcripts and generating answer…");

  try {
    const response = await fetchJson("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        playlist_id: state.activePlaylistId,
        question,
        video_id: els.videoFilter.value || null,
        history: state.history.slice(-6),
        top_k: 6,
        stream: false,
      }),
    });

    if (revision !== state.chatRevision) return;
    loadingMsg.remove();
    appendMessage("assistant", response.answer, {
      sources: response.sources,
      found: response.found,
    });

    state.history.push(
      { role: "user", content: question },
      { role: "assistant", content: response.answer }
    );
  } catch (err) {
    if (revision === state.chatRevision) {
      loadingMsg.remove();
      const message = appendMessage("assistant", `Couldn’t answer: ${err.message}`, { found: false });
      if (err.code === "RATE_LIMIT_EXCEEDED") {
        showRetry(err, message.querySelector(".message-body") || message);
      }
    }
  } finally {
    if (revision === state.chatRevision) {
      state.isBusy = false;
      void refreshUsage();
      refreshChatControls();
      els.chatInput.focus();
    }
  }
}

function clearChat() {
  state.chatRevision += 1;
  state.isBusy = false;
  state.history = [];
  els.chatInput.value = "";
  els.chatMessages.replaceChildren(els.chatEmptyState);
  els.chatEmptyState.hidden = false;
  refreshChatControls();
}

els.authForm.addEventListener("submit", handleAuth);
els.authSwitch.addEventListener("click", () => setAuthMode(state.authMode === "login" ? "signup" : "login"));
els.logoutBtn.addEventListener("click", handleLogout);
els.ingestForm.addEventListener("submit", handleIngestSubmit);
els.retryCaptions.addEventListener("click", () => {
  const request = captionRetryRequest();
  if (request) void submitIngest(request);
});
els.videoFilter.addEventListener("change", clearChat);
els.playlistSelect.addEventListener("change", (e) => {
  setActivePlaylist(e.target.value);
});
els.deletePlaylistBtn.addEventListener("click", () => {
  if (state.activePlaylistId) {
    els.deleteDialog.returnValue = "";
    els.deleteDialog.showModal();
  }
});
els.deleteDialog.addEventListener("close", async () => {
  if (els.deleteDialog.returnValue !== "confirm" || !state.activePlaylistId) return;
  try {
    await fetchJson(`/api/playlists/${encodeURIComponent(state.activePlaylistId)}`, {
      method: "DELETE",
    });
    clearChat();
    await Promise.all([loadPlaylists(), refreshUsage()]);
  } catch (err) {
    els.urlError.hidden = false;
    showRetry(err, els.urlError);
  }
});
els.chatForm.addEventListener("submit", handleChatSubmit);
els.clearChatBtn.addEventListener("click", clearChat);
els.chatInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    els.chatForm.requestSubmit();
  }
});
document.querySelectorAll(".sample-chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    if (!canAsk()) return;
    els.chatInput.value = chip.dataset.prompt || "";
    els.chatForm.requestSubmit();
  });
});

window.addEventListener("pageshow", (event) => {
  if (!event.persisted) return;
  showSignIn();
  els.authForm.hidden = true;
  els.sessionNotice.textContent = "Checking your session…";
  els.sessionNotice.hidden = false;
  restoreSession();
});

checkHealth();
restoreSession();
