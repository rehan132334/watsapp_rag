const state = { events: [], stage: "" };

function escapeHtml(value) {
  const div = document.createElement("div");
  div.textContent = String(value ?? "");
  return div.innerHTML;
}

function formatTime(value) {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? "-" : date.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
}

async function jsonFetch(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

async function refresh() {
  const session = document.getElementById("session-filter").value;
  const sessionQuery = session ? `&session=${encodeURIComponent(session)}` : "";

  const [summary, eventsPayload, sessions, health] = await Promise.all([
    jsonFetch("/api/summary"),
    jsonFetch(`/api/events?limit=300${sessionQuery}`),
    jsonFetch("/api/sessions"),
    jsonFetch("/api/health"),
  ]);

  state.events = eventsPayload.events;
  document.getElementById("metric-events").textContent = summary.events;
  document.getElementById("metric-cache").textContent = summary.cache_hits;
  document.getElementById("metric-pii").textContent = summary.pii_redactions;
  document.getElementById("metric-blocks").textContent = summary.guarded_blocks;

  const healthDot = document.getElementById("health-dot");
  healthDot.classList.toggle("ready", health.embedding_model_loaded);
  document.getElementById("health-text").textContent = health.embedding_model_loaded ? "Loaded in memory" : "Loading or CPU";

  const sessionSelect = document.getElementById("session-filter");
  const currentSession = sessionSelect.value;
  sessionSelect.innerHTML = '<option value="">All sessions</option>' + sessions.sessions.map(session => `<option value="${escapeHtml(session)}">${escapeHtml(session)}</option>`).join("");
  sessionSelect.value = currentSession;

  renderRecent();
  renderStageBars(summary.stage_counts);
  renderTable();
}

function renderRecent() {
  const container = document.getElementById("recent-events");
  container.innerHTML = state.events.slice(0, 12).map(event => `
    <div class="timeline-item">
      <span class="timeline-time">${escapeHtml(formatTime(event.created_at))}</span>
      <span class="status-pill ${escapeHtml(event.status)}">${escapeHtml(event.stage)} · ${escapeHtml(event.status)}</span>
      <span>${escapeHtml(JSON.stringify(event.details))}</span>
    </div>
  `).join("") || '<div class="timeline-item"><span>No events yet</span></div>';
  document.getElementById("event-count").textContent = `${state.events.length} events`;
}

function renderStageBars(stageCounts) {
  const entries = Object.entries(stageCounts).sort((a, b) => b[1] - a[1]);
  const max = Math.max(...entries.map(([, count]) => count), 1);
  document.getElementById("stage-bars").innerHTML = entries.map(([stage, count]) => `
    <div class="stage-row">
      <span>${escapeHtml(stage)}</span>
      <div class="bar-track"><div class="bar-fill" style="width:${(count / max) * 100}%"></div></div>
      <strong>${count}</strong>
    </div>
  `).join("") || '<div class="stage-row"><span>No events</span></div>';
}

function renderTable() {
  const stage = document.getElementById("stage-filter").value;
  const filtered = stage ? state.events.filter(event => event.stage === stage) : state.events;
  document.getElementById("event-table").innerHTML = filtered.slice(0, 200).map(event => `
    <tr>
      <td>${escapeHtml(formatTime(event.created_at))}</td>
      <td>${escapeHtml(event.session_id)}</td>
      <td>${escapeHtml(event.stage)}</td>
      <td><span class="status-pill ${escapeHtml(event.status)}">${escapeHtml(event.status)}</span></td>
      <td><code>${escapeHtml(JSON.stringify(event.details))}</code></td>
    </tr>
  `).join("") || '<tr><td colspan="5">No matching events</td></tr>';
}

async function sendQuery() {
  const button = document.getElementById("send-button");
  const sessionId = document.getElementById("test-session").value.trim() || "dashboard-session";
  const query = document.getElementById("test-question").value.trim();
  if (!query) return;

  button.disabled = true;
  button.textContent = "Processing...";
  document.getElementById("response-meta").textContent = "Processing request";

  try {
    const result = await jsonFetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, query }),
    });

    document.getElementById("response-answer").textContent = result.answer;
    document.getElementById("response-meta").textContent = `${result.cache_hit ? "Semantic cache" : result.model || "Blocked"}`;
    document.getElementById("response-sources").innerHTML = result.sources.map(source => `<div class="source-item">${escapeHtml(source)}</div>`).join("");
    await refresh();
  } catch (error) {
    document.getElementById("response-answer").textContent = `Request failed: ${error.message}`;
    document.getElementById("response-meta").textContent = "Error";
  } finally {
    button.disabled = false;
    button.textContent = "Send question";
  }
}

for (const button of document.querySelectorAll(".nav-item")) {
  button.addEventListener("click", () => {
    document.querySelectorAll(".nav-item").forEach(item => item.classList.remove("active"));
    button.classList.add("active");

    const view = button.dataset.view;
    document.querySelectorAll(".view").forEach(section => section.classList.remove("active"));
    document.getElementById(`${view}-view`).classList.add("active");
    document.getElementById("view-title").textContent = view === "test" ? "Test console" : view === "events" ? "Event log" : "Overview";
  });
}

document.getElementById("refresh-button").addEventListener("click", refresh);
document.getElementById("stage-filter").addEventListener("change", renderTable);
document.getElementById("session-filter").addEventListener("change", refresh);
document.getElementById("send-button").addEventListener("click", sendQuery);

document.getElementById("test-question").addEventListener("keydown", event => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") sendQuery();
});

refresh().catch(error => console.error(error));
setInterval(() => refresh().catch(error => console.error(error)), 3000);
