from __future__ import annotations

import json
from pathlib import Path
from urllib import error, request

from ai_chatter.config import APP_DIR, AppConfig
from ai_chatter.env_tools import get_env_value
from ai_chatter.models import ChatterMessage, Observation
from ai_chatter.persistence import MemoryStore
from ai_chatter.personality import PersonalityEngine


class GeminiClient:
    def __init__(self, config: AppConfig, personality: PersonalityEngine) -> None:
        self.config = config
        self.personality = personality
        self.dotenv_path = APP_DIR / ".env"

    def generate_chatters(self, observation: Observation, memory: MemoryStore, followup_targets: list[str]) -> tuple[list[ChatterMessage], str]:
        api_key = get_env_value(self.config.provider.api_key_env, self.dotenv_path)
        if not api_key:
            return [], (f"Missing {self.config.provider.api_key_env}. Set it in the current shell, Windows user env, or {self.dotenv_path.name}.")
        prompt = self._build_prompt(observation, memory, followup_targets)
        try:
            from google import genai  # type: ignore
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(model=self.config.provider.model, contents=prompt)
            text = getattr(response, "text", "") or ""
            return self._parse_messages(text), "gemini_sdk"
        except ImportError:
            return self._generate_rest(prompt, api_key)
        except Exception as exc:
            return [], f"Gemini SDK call failed: {exc}"

    def _generate_rest(self, prompt: str, api_key: str) -> tuple[list[ChatterMessage], str]:
        url = "https://generativelanguage.googleapis.com/v1beta/models/" f"{self.config.provider.model}:generateContent?key={api_key}"
        payload = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": self.config.provider.temperature, "maxOutputTokens": self.config.provider.max_output_tokens}}
        data = json.dumps(payload).encode("utf-8")
        req = request.Request(url, data=data, headers={"Content-Type": "application/json"})
        try:
            with request.urlopen(req, timeout=self.config.provider.request_timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except error.URLError as exc:
            return [], f"Gemini REST call failed: {exc}"
        text = body.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
        return self._parse_messages(text), "gemini_rest"

    def _build_prompt(self, observation: Observation, memory: MemoryStore, followup_targets: list[str]) -> str:
        system = self.personality.system_prompt(self.config.persona)
        recent = "\n".join(f"- {item.kind}: {item.value}" for item in memory.recent(self.config.runtime.max_prompt_memories))
        recent_chat = "\n".join(f"- {item.value}" for item in memory.recent_by_kind("chat_message", 10)) or "- none"
        chatter_state = "\n".join(f"- {item.value}" for item in memory.recent_by_kind("chatter_state", 8)) or "- none"
        visible = observation.screen.ocr_text or "none"
        mic_transcript = observation.transcript.text or "none"
        system_transcript = observation.system_audio.text or "none"
        title = observation.focus.window_title or "none"
        app = observation.focus.app_name or "unknown"
        notes = "\n".join(observation.notes) or "none"
        events = "\n".join(f"- {event.kind}: {event.detail}" for event in observation.events) or "- none"
        conversation = observation.conversation or {}
        topic_labels = ", ".join(conversation.get("current_topic_labels", [])) or "none"
        relevant_chatters = self.personality.select_relevant_chatters(
            conversation.get("current_topic_labels", []),
            conversation.get("likely_targets", []),
            count=max(3, self.config.runtime.max_messages_per_turn + 1),
        )
        roster = json.dumps(relevant_chatters, indent=2)
        max_count = self.config.runtime.max_messages_per_turn
        targets = ", ".join(followup_targets) if followup_targets else "none"
        conversation_json = json.dumps(conversation, indent=2) if conversation else "{}"
        return (
            f"{system}\n\nCurrent app: {app}\nWindow title: {title}\nLive OCR text: {visible}\nMicrophone transcript: {mic_transcript}\nSystem audio transcript: {system_transcript}\nObserver notes: {notes}\nDetected events:\n{events}\nConversation state:\n{conversation_json}\nConversation topic labels: {topic_labels}\nRecent chat thread:\n{recent_chat}\nPer-chatter continuity:\n{chatter_state}\nRecent memory:\n{recent or '- none'}\nFollow-up targets: {targets}\n\nRelevant chatter roster for this moment:\n{roster}\n\n"
            f"Return a JSON array with 0 to {max_count} chat messages. Usually return 1. Return 2 only if it feels natural. Prefer the relevant chatter roster over everyone else. Use their interests, reply_style, activity_weight, quirks, and continuity. If the streamer is directly addressing chat, prefer a chatter who fits the topic and is likely to answer. Each element must have keys: username, persona, text. Respect source confidence, direct_address_score, and current_topic_score from conversation state. Ignore weak/noisy context. Avoid repetition. Keep each text under 140 characters. Make it feel like real recurring viewers, not assistants."
        )

    def _parse_messages(self, text: str) -> list[ChatterMessage]:
        raw = (text or "").strip()
        if not raw:
            return []
        start = raw.find("[")
        end = raw.rfind("]")
        if start == -1 or end == -1:
            return []
        try:
            payload = json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            return []
        messages: list[ChatterMessage] = []
        for item in payload:
            username = str(item.get("username", "")).strip()
            persona = str(item.get("persona", "")).strip()
            text_value = str(item.get("text", "")).strip().replace("\r", " ").replace("\n", " ")
            if not username or not text_value:
                continue
            messages.append(ChatterMessage(author=username, username=username, persona=persona, text=text_value[:180], reason="multi_chat_turn"))
        return messages
