const state = { lastSignature: "", lastTypingKey: "" };
const colors = ["#3b82f6", "#ef4444", "#f59e0b", "#10b981", "#8b5cf6", "#ec4899", "#06b6d4", "#f97316", "#14b8a6", "#a855f7"];

function avatarColor(name) { let total = 0; for (const ch of name) total += ch.charCodeAt(0); return colors[total % colors.length]; }
function initials(name) { return (name || "?").slice(0, 2).toUpperCase(); }
function signature(messages) { return JSON.stringify(messages.map((m) => [m.username, m.text, m.created_at])); }
function escapeHtml(text) {
  return String(text).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;").replaceAll("'", "&#039;");
}

function renderMessages(messages) {
  const root = document.getElementById("messages");
  if (!messages.length) { 
    if (document.body.classList.contains("obs-mode")) {
      root.innerHTML = `<div class="message"><div class="avatar" style="background:#10b981; font-size:18px;">🟢</div><div class="message-main"><div class="message-head"><span class="username" style="color:#10b981;">System</span><span class="persona">pulsechat</span></div><div class="text" style="color:#a7f3d0;">PulseChat Overlay Active & Listening...</div></div></div>`;
    } else {
      root.innerHTML = '<div class="empty"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"></path></svg><span>Waiting for chat...</span></div>'; 
    }
    return; 
  }
  
  // In OBS mode, strictly limit to the last 5 messages to keep it ultra compact
  const renderList = document.body.classList.contains("obs-mode") ? messages.slice(-5) : messages;

  root.innerHTML = renderList.map((message) => {
    const color = avatarColor(message.username || message.author || "??");
    const name = message.username || message.author;
    const time = message.created_at ? new Date(message.created_at).toLocaleTimeString([], {hour:'2-digit',minute:'2-digit'}) : '';
    return `<div class="message"><div class="avatar" style="background:${color}">${initials(name)}</div><div class="message-main"><div class="message-head"><span class="username" style="color:${color}">${escapeHtml(name)}</span><span class="persona">${escapeHtml(message.persona || "regular")}</span>${time ? `<span class="time">${time}</span>` : ''}</div><div class="text">${escapeHtml(message.text || "")}</div></div></div>`;
  }).join("");
  
  if (isNearBottom || messages.length <= 10) {
    root.scrollTop = root.scrollHeight;
  }
}

function renderTypingIndicator(typingUsernames) {
  const container = document.getElementById("typing-bar");
  if (!typingUsernames || !typingUsernames.length) {
    container.classList.remove("visible");
    return;
  }
  container.classList.add("visible");
  
  const avatars = typingUsernames.map(name => {
    const color = avatarColor(name);
    return `<div class="typing-avatar" style="background:${color}" title="${escapeHtml(name)}">${initials(name)}</div>`;
  }).join("");
  
  const names = typingUsernames.length <= 3 
    ? typingUsernames.join(", ") 
    : typingUsernames.slice(0, 2).join(", ") + ` +${typingUsernames.length - 2}`;
  
  container.innerHTML = `
    <div class="typing-content">
      <div class="typing-avatars">${avatars}</div>
      <div class="typing-info">
        <span class="typing-names">${escapeHtml(names)}</span>
        <span class="typing-label">typing</span>
        <span class="typing-dots"><span>.</span><span>.</span><span>.</span></span>
      </div>
    </div>
  `;
}

function updateStatusPill(payload) {
  const pill = document.getElementById('provider-pill');
  const inflight = payload.inflight_generations || 0;
  const pending = payload.pending_messages || 0;
  const typing = (payload.typing_usernames || []).length;
  
  if (payload.provider_error) {
    pill.textContent = 'Error';
    pill.className = 'pill pill-error';
  } else if (typing > 0 || inflight > 0) {
    pill.textContent = `${typing} generating`;
    pill.className = 'pill pill-active';
  } else if (pending > 0) {
    pill.textContent = `${pending} pending`;
    pill.className = 'pill pill-pending';
  } else {
    pill.textContent = 'Live';
    pill.className = 'pill pill-live';
  }
}

async function refresh() {
  try {
    const response = await fetch('/api/state', { cache: 'no-store' });
    const payload = await response.json();
    
    document.getElementById('chat-title').textContent = payload.title || 'PulseChat Live';
    updateStatusPill(payload);
    
    // Layout synchronization
    if (payload.layout && !window.isDragging) {
      const cam = document.getElementById("obs-camera");
      const chat = document.getElementById("chat-draggable");
      if (cam && payload.layout.camera) {
        if (payload.layout.camera.top) cam.style.top = payload.layout.camera.top;
        if (payload.layout.camera.left) cam.style.left = payload.layout.camera.left;
      }
      if (chat && payload.layout.chat) {
        if (payload.layout.chat.top) chat.style.top = payload.layout.chat.top;
        if (payload.layout.chat.left) chat.style.left = payload.layout.chat.left;
      }
    }
    
    // Typing indicator
    const typingKey = JSON.stringify(payload.typing_usernames || []);
    if (typingKey !== state.lastTypingKey) {
      state.lastTypingKey = typingKey;
      renderTypingIndicator(payload.typing_usernames || []);
    }
    
    // Messages
    const sig = signature(payload.chat_log || []);
    if (sig !== state.lastSignature) { 
      state.lastSignature = sig; 
      renderMessages(payload.chat_log || []); 
    }
  } catch (error) {
    document.getElementById('provider-pill').textContent = 'Disconnected';
    document.getElementById('provider-pill').className = 'pill pill-error';
  }
}

// Popout functionality
const popoutBtn = document.getElementById('popout-btn');
if (popoutBtn) {
  popoutBtn.addEventListener('click', () => {
    window.open(window.location.href, 'PulseChatPopout', 'width=450,height=800,menubar=no,toolbar=no,location=no,status=no');
  });
  if (window.opener && window.opener !== window) {
    popoutBtn.style.display = 'none';
  }
}

refresh();
setInterval(refresh, 800);
