// script.js — Polls the API every 3s and updates the sidebar live

const eventsList   = document.getElementById("events-list");
const summaryBody  = document.getElementById("summary-body");
const statusBadge  = document.getElementById("status");

function handleStreamError() {
  document.getElementById("overlay-msg").style.display = "flex";
  statusBadge.textContent = "Disconnected";
  statusBadge.className   = "status error";
}

function timeAgo(isoString) {
  const diff = Math.floor((Date.now() - new Date(isoString)) / 1000);
  if (diff < 60)   return `${diff}s ago`;
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  return `${Math.floor(diff / 3600)}h ago`;
}

async function refreshEvents() {
  try {
    const res    = await fetch("/api/events");
    const events = await res.json();

    if (events.length === 0) {
      eventsList.innerHTML = '<li class="placeholder">No events yet</li>';
      return;
    }

    eventsList.innerHTML = events.map(e => `
      <li>
        <div>
          <div class="name">${e.name}</div>
          <div class="time">${timeAgo(e.timestamp)}</div>
        </div>
        <span class="conf">${e.confidence.toFixed(1)}%</span>
      </li>
    `).join("");
  } catch (_) { /* API not ready yet */ }
}

async function refreshSummary() {
  try {
    const res     = await fetch("/api/summary");
    const summary = await res.json();

    if (summary.length === 0) {
      summaryBody.innerHTML = '<tr><td colspan="3" class="placeholder">No data yet</td></tr>';
      return;
    }

    summaryBody.innerHTML = summary.map(s => `
      <tr>
        <td>${s.name}</td>
        <td>${s.visits}</td>
        <td>${s.avg_conf}%</td>
      </tr>
    `).join("");
  } catch (_) { /* API not ready yet */ }
}

// Poll every 3 seconds
refreshEvents();
refreshSummary();
setInterval(refreshEvents,  3000);
setInterval(refreshSummary, 5000);
