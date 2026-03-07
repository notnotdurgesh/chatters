const state = { lastSignature: "" };
const colors = ["#7dd3fc", "#fca5a5", "#fdba74", "#86efac", "#c4b5fd", "#f9a8d4", "#67e8f9"];

function avatarColor(name) { let total = 0; for (const ch of name) total += ch.charCodeAt(0); return colors[total % colors.length]; }
function initials(name) { return (name || "?").slice(0, 2).toUpperCase(); }
function signature(messages) { return JSON.stringify(messages.map((m) => [m.username, m.text, m.created_at])); }
function escapeHtml(text) {
  return String(text).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;").replaceAll("'", "&#039;");
}
function renderMessages(messages) {
  const root = document.getElementById("messages");
  if (!messages.length) { root.innerHTML = '<div class="empty">Waiting for chat activity...</div>'; return; }
  root.innerHTML = messages.map((message) => {
    const color = avatarColor(message.username || message.author || "??");
    return `<article class="message"><div class="avatar" style="background:${color}">${initials(message.username || message.author)}</div><div class="message-main"><div class="message-head"><span class="username">${escapeHtml(message.username || message.author)}</span><span class="persona">${escapeHtml(message.persona || "regular")}</span></div><div class="text">${escapeHtml(message.text || "")}</div></div></article>`;
  }).join("");
  root.scrollTop = root.scrollHeight;
}
async function refresh() {
  try {
    const response = await fetch('/api/state', { cache: 'no-store' });
    const payload = await response.json();
    document.getElementById('chat-title').textContent = payload.title || 'PulseChat Live';
    document.getElementById('provider-pill').textContent = payload.provider_error ? 'Provider Issue' : 'Live';
    document.getElementById('app-pill').textContent = payload.app || 'unknown';
    document.getElementById('window-title').textContent = payload.window_title || 'Waiting for stream context...';
    document.getElementById('mic-transcript').textContent = payload.mic_transcript || 'none';
    document.getElementById('system-transcript').textContent = payload.system_audio_transcript || 'none';
    document.getElementById('topic').textContent = payload.conversation?.current_topic || 'none';
    document.getElementById('reply-reason').textContent = payload.conversation?.reason || 'quiet';
    document.getElementById('footer-status').textContent = payload.provider_error || `Pending follow-ups: ${payload.pending_messages ?? 0}`;
    const sig = signature(payload.chat_log || []);
    if (sig !== state.lastSignature) { state.lastSignature = sig; renderMessages(payload.chat_log || []); }
  } catch (error) {
    document.getElementById('footer-status').textContent = 'Waiting for localhost runtime...';
  }
}
refresh();
setInterval(refresh, 1200);
