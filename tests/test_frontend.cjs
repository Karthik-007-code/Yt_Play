const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { test } = require("node:test");
const vm = require("node:vm");

const source = readFileSync(require.resolve("../static/app.js"), "utf8")
  .replace(/\ncheckHealth\(\);\nrestoreSession\(\);\s*$/, "");

function app() {
  const nodes = new Map();
  const document = {
    getElementById(id) {
      if (!nodes.has(id)) nodes.set(id, { addEventListener() {}, replaceChildren() {}, value: "" });
      return nodes.get(id);
    },
    querySelector(selector) { return this.getElementById(selector); },
    querySelectorAll() { return []; },
  };
  const context = vm.createContext({
    document, URL, window: { addEventListener() {} }, clearTimeout,
    crypto: require("node:crypto").webcrypto,
  });
  vm.runInContext(source, context);
  return (script) => vm.runInContext(script, context);
}

test("Ask requires ready metadata and positive active chunks", () => {
  const run = app();
  run('state.username = "alice"; state.activePlaylistId = "PL";');
  for (const status of ["pending", "error", "unavailable", "ready"]) {
    assert.equal(run(`state.videos = [{transcript_status: "${status}", chunk_count: 0}]; canAsk()`), false);
  }
  assert.equal(run('state.videos[0].chunk_count = 2; canAsk()'), true);
  assert.equal(run('state.videos[0].transcript_status = "error"; canAsk()'), false);
});

test("retry is explicit and reuses only an uncertain operation key", async () => {
  const run = app();
  await run(`
    state.username = "alice";
    state.activePlaylistId = "video:Wb8Tq_HD4E8";
    state.videos = [{transcript_status: "error", chunk_count: 0}];
    const keys = [];
    playVideoAt = () => {};
    refreshUsage = async () => {};
    startPollingJob = () => {};
    fetchJson = async (url, options) => {
      keys.push(options.headers["Idempotency-Key"]);
      if (keys.length === 1) throw new Error("network");
      return {job_id: "job", playlist_id: state.activePlaylistId};
    };
    (async () => {
      const retry = captionRetryRequest();
      await Promise.all([submitIngest(retry), submitIngest(retry)]);
      await submitIngest(retry);
      els.ingestBtn.disabled = false;
      await submitIngest(retry);
    })()
  `);
  assert.equal(run("keys.length"), 3);
  assert.equal(run("keys[0] === keys[1]"), true);
  assert.equal(run("keys[1] === keys[2]"), false);
});
