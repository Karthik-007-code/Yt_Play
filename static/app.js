const state = {
  playlists: [],
  activePlaylistId: "",
  videos: [],
  history: [],
  activeJobId: null,
  pollTimer: null,
  ytPlayer: null,
  ytReady: false,
  currentVideoId: null,
  pendingPlay: null,
  isBusy: false,
};

const els = {
  healthStatus: document.getElementById("health-status"),
  ingestForm: document.getElementById("ingest-form"),
  playlistUrl: document.getElementById("playlist-url"),
  forceIngest: document.getElementById("force-ingest"),
  ingestBtn: document.getElementById("ingest-btn"),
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

// Safe DOM-based YouTube IFrame API initialization
function initYouTubePlayer() {
  if (state.ytPlayer) return;
  state.ytPlayer = new window.YT.Player("yt-player", {
    height: "100%",
    width: "100%",
    playerVars: {
      rel: 0,
      modestbranding: 1,
      playsinline: 1,
      origin: window.location.origin,
    },
    events: {
      onReady: () => {
        state.ytReady = true;
        if (state.pendingPlay) {
          const { videoId, seconds, title } = state.pendingPlay;
          state.pendingPlay = null;
          playVideoAt(videoId, seconds, title);
        }
      },
    },
  });
}

window.onYouTubeIframeAPIReady = initYouTubePlayer;
if (window.YT && window.YT.Player) {
  initYouTubePlayer();
}

function playVideoAt(videoId, seconds = 0, title = "") {
  if (!videoId) return;
  const startSec = Math.max(0, Math.floor(Number(seconds) || 0));

  els.playerPlaceholder.hidden = true;
  els.nowPlayingTitle.textContent = title || `Video ${videoId}`;
  els.nowPlayingTime.textContent = formatTime(startSec);
  els.nowPlayingTime.hidden = false;

  document.querySelectorAll(".video-item-btn").forEach((btn) => {
    btn.classList.toggle("is-active", btn.dataset.videoId === videoId);
  });

  if (!state.ytReady || !state.ytPlayer) {
    state.pendingPlay = { videoId, seconds: startSec, title };
    return;
  }

  if (state.currentVideoId === videoId) {
    state.ytPlayer.seekTo(startSec, true);
    state.ytPlayer.playVideo();
  } else {
    state.currentVideoId = videoId;
    state.ytPlayer.loadVideoById({ videoId, startSeconds: startSec });
  }
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || `Request failed (${res.status})`);
  }
  return data;
}

async function checkHealth() {
  try {
    const data = await fetchJson("/api/health");
    const allKeys = Object.values(data.keys_configured || {}).every(Boolean);
    els.healthStatus.className = `health-pill ${allKeys ? "is-ok" : "is-error"}`;
    const span = els.healthStatus.querySelector("span:last-child");
    span.textContent = allKeys ? `Ready · ${data.groq_model}` : "Missing API keys";
  } catch (err) {
    els.healthStatus.className = "health-pill is-error";
    els.healthStatus.querySelector("span:last-child").textContent = "Backend unreachable";
  }
}

async function loadPlaylists(selectPlaylistId = null) {
  try {
    const playlists = await fetchJson("/api/playlists");
    state.playlists = playlists;
    renderPlaylistDropdown(selectPlaylistId);
  } catch (err) {
    showUrlError(err.message);
  }
}

function renderPlaylistDropdown(preferredId = null) {
  els.playlistSelect.replaceChildren();
  if (!state.playlists.length) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = "No indexed playlists yet";
    els.playlistSelect.append(opt);
    setActivePlaylist("");
    return;
  }

  for (const pl of state.playlists) {
    const opt = document.createElement("option");
    opt.value = pl.playlist_id;
    opt.textContent = `${pl.playlist_title} (${pl.video_count} videos, ${pl.chunk_count} chunks)`;
    els.playlistSelect.append(opt);
  }

  const targetId =
    preferredId && state.playlists.some((p) => p.playlist_id === preferredId)
      ? preferredId
      : state.playlists.some((p) => p.playlist_id === state.activePlaylistId)
        ? state.activePlaylistId
        : state.playlists[0].playlist_id;

  els.playlistSelect.value = targetId;
  setActivePlaylist(targetId);
}

async function setActivePlaylist(playlistId) {
  state.activePlaylistId = playlistId;
  const hasPlaylist = Boolean(playlistId);
  els.deletePlaylistBtn.disabled = !hasPlaylist;
  els.chatInput.disabled = !hasPlaylist;
  els.chatSendBtn.disabled = !hasPlaylist || state.isBusy;
  els.videoFilter.disabled = !hasPlaylist;

  if (!hasPlaylist) {
    state.videos = [];
    renderVideos();
    return;
  }

  try {
    const videos = await fetchJson(`/api/playlists/${encodeURIComponent(playlistId)}/videos`);
    state.videos = videos;
    renderVideos();
  } catch (err) {
    state.videos = [];
    renderVideos();
  }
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
    li.textContent = state.activePlaylistId
      ? "No indexed transcripts found for this playlist."
      : "No playlist selected.";
    els.videosList.append(li);
    return;
  }

  for (const vid of state.videos) {
    const opt = document.createElement("option");
    opt.value = vid.video_id;
    opt.textContent = vid.video_title;
    els.videoFilter.append(opt);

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
    img.src = vid.thumbnail || `https://i.ytimg.com/vi/${vid.video_id}/hqdefault.jpg`;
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
    metaParts.push(`${vid.chunk_count} chunks`);

    const metaEl = document.createElement("span");
    metaEl.className = "video-info-meta";
    metaEl.textContent = metaParts.join(" · ");

    info.append(titleEl, metaEl);
    btn.append(img, info);
    li.append(btn);
    els.videosList.append(li);
  }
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
  showUrlError("");

  const url = els.playlistUrl.value.trim();
  if (!url) {
    showUrlError("Please enter a YouTube playlist or video URL.");
    return;
  }

  els.ingestBtn.disabled = true;
  try {
    const data = await fetchJson("/api/playlists/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        url,
        force: els.forceIngest.checked,
      }),
    });
    state.activeJobId = data.job_id;
    startPollingJob(data.job_id, data.playlist_id);
  } catch (err) {
    showUrlError(err.message);
    els.ingestBtn.disabled = false;
  }
}

function startPollingJob(jobId, playlistId) {
  if (state.pollTimer) {
    clearTimeout(state.pollTimer);
  }

  els.progressCard.hidden = false;
  els.ingestWarning.hidden = true;
  els.ingestError.hidden = true;
  els.statusLabel.textContent = "Starting ingestion…";
  els.ingestCounts.textContent = "0 / 0";
  els.progressBar.value = 0;

  const poll = async () => {
    try {
      const job = await fetchJson(`/api/jobs/${encodeURIComponent(jobId)}`);
      renderJobProgress(job);

      if (job.status === "queued" || job.status === "running") {
        state.pollTimer = setTimeout(poll, 1200);
      } else {
        els.ingestBtn.disabled = false;
        if (job.status === "done") {
          await loadPlaylists(playlistId);
        }
      }
    } catch (err) {
      els.ingestError.hidden = false;
      els.ingestError.textContent = err.message;
      els.ingestBtn.disabled = false;
    }
  };

  poll();
}

function renderJobProgress(job) {
  const total = job.total_videos || 0;
  const processed = job.processed || 0;
  const pct = total > 0 ? Math.round((processed / total) * 100) : 0;

  els.progressBar.value = job.status === "done" ? 100 : pct;
  els.ingestCounts.textContent = `${processed} / ${total} (${job.indexed} indexed)`;

  const titlePart = job.playlist_title ? ` · ${job.playlist_title}` : "";
  els.statusLabel.textContent = `Status: ${job.status}${titlePart}`;

  if (job.error) {
    els.ingestError.hidden = false;
    els.ingestError.textContent = job.error;
  }

  if (job.skipped && job.skipped.length > 0) {
    els.ingestWarning.hidden = false;
    els.ingestWarning.textContent =
      `Skipped ${job.skipped.length} video${job.skipped.length === 1 ? "" : "s"} ` +
      `(no transcript available or private/unavailable).`;
  }

  els.ingestVideoList.replaceChildren();
  for (const v of job.videos || []) {
    const li = document.createElement("li");
    const extra = v.reason
      ? ` — ${v.reason}`
      : v.chunks_count
        ? ` (${v.chunks_count} chunks, ${v.language || ""})`
        : "";
    li.textContent = `[${v.status}] ${v.title}${extra}`;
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

      const scoreSpan = document.createElement("span");
      scoreSpan.className = "muted";
      scoreSpan.textContent = `score ${src.score.toFixed(2)}`;

      const snippetP = document.createElement("p");
      snippetP.style.margin = "0.2rem 0 0";
      snippetP.textContent = src.text_snippet;

      head.append(labelBtn, scoreSpan);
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
  if (state.isBusy || !state.activePlaylistId) return;

  const question = els.chatInput.value.trim();
  if (!question) return;

  state.isBusy = true;
  els.chatSendBtn.disabled = true;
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
    loadingMsg.remove();
    appendMessage("assistant", `Error: ${err.message}`, { found: false });
  } finally {
    state.isBusy = false;
    els.chatSendBtn.disabled = !state.activePlaylistId;
    els.chatInput.focus();
  }
}

function clearChat() {
  state.history = [];
  els.chatMessages.replaceChildren(els.chatEmptyState);
  els.chatEmptyState.hidden = false;
}

els.ingestForm.addEventListener("submit", handleIngestSubmit);
els.playlistSelect.addEventListener("change", (e) => {
  clearChat();
  setActivePlaylist(e.target.value);
});
els.deletePlaylistBtn.addEventListener("click", () => {
  if (state.activePlaylistId) {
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
    await loadPlaylists();
  } catch (err) {
    showUrlError(err.message);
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
    if (!state.activePlaylistId) return;
    els.chatInput.value = chip.dataset.prompt || "";
    els.chatForm.requestSubmit();
  });
});

checkHealth();
loadPlaylists();
