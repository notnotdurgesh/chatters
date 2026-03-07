from __future__ import annotations

import time
from collections import deque

from ai_chatter.config import AppConfig
from ai_chatter.models import ChatterMessage, Observation
from ai_chatter.persistence import MemoryStore
from ai_chatter.personality import PersonalityEngine
from ai_chatter.provider import GeminiClient


class ChatterBrain:
    def __init__(self, config: AppConfig, memory: MemoryStore, personality: PersonalityEngine, provider: GeminiClient) -> None:
        self.config = config
        self.memory = memory
        self.personality = personality
        self.provider = provider
        self.last_message_at = 0.0
        self.last_focus_signature = ""
        self.last_provider_error = ""
        self.recent_texts: list[str] = []
        self.user_last_spoke_at: dict[str, float] = {}
        self.recent_speakers: list[str] = []
        self.pending_messages: deque[tuple[float, ChatterMessage]] = deque()
        self.user_styles: dict[str, dict[str, str]] = {}

    def process(self, observation: Observation) -> list[ChatterMessage]:
        self._remember_observation(observation)
        queued = self._pop_due_pending()
        if queued:
            return queued
        if not self._should_generate(observation):
            return []
        followup_targets = observation.conversation.get("likely_targets", []) if observation.conversation else self._followup_targets(observation)
        messages, source = self.provider.generate_chatters(observation, self.memory, followup_targets)
        if not messages:
            self.last_provider_error = source
            return []
        filtered = self._filter_messages(messages, followup_targets, observation)
        if not filtered:
            return []
        self.last_provider_error = ""
        self.last_focus_signature = self._focus_signature(observation)
        self._enqueue_messages(filtered, observation, source)
        return self._pop_due_pending()

    def _enqueue_messages(self, messages: list[ChatterMessage], observation: Observation, source: str) -> None:
        now = time.time()
        base_delay = 0.0
        for index, message in enumerate(messages):
            scheduled = now + base_delay
            message.reason = self._reason(observation, source)
            self.pending_messages.append((scheduled, message))
            base_delay += 2.0 if observation.transcript.text else 3.5
            if index > 0:
                base_delay += 1.5

    def _pop_due_pending(self) -> list[ChatterMessage]:
        now = time.time()
        if not self.pending_messages:
            return []
        scheduled, message = self.pending_messages[0]
        if scheduled > now:
            return []
        self.pending_messages.popleft()
        self._commit_message(message, now)
        return [message]

    def _commit_message(self, message: ChatterMessage, now: float) -> None:
        self.last_message_at = now
        self.recent_texts.append(message.text)
        self.recent_texts = self.recent_texts[-20:]
        self.user_last_spoke_at[message.username] = now
        self.recent_speakers.append(message.username)
        self.recent_speakers = self.recent_speakers[-8:]
        self.memory.remember("chat_message", f"{message.username}: {message.text}")
        self._remember_chatter_state(message)

    def _remember_chatter_state(self, message: ChatterMessage) -> None:
        tone = "excited" if any(c in message.text for c in "!?") else "steady"
        if len(message.text) < 45:
            tone += ", short"
        state = f"{message.username} | persona={message.persona or 'regular'} | recent_tone={tone}"
        self.memory.remember("chatter_state", state)
        self.user_styles[message.username] = {"persona": message.persona or "regular", "recent_tone": tone}

    def _filter_messages(self, messages: list[ChatterMessage], followup_targets: list[str], observation: Observation) -> list[ChatterMessage]:
        now = time.time()
        filtered: list[ChatterMessage] = []
        seen_users: set[str] = set()
        relevant_chatters = {name.lower() for name in observation.conversation.get("relevant_chatters", [])} if observation.conversation else set()
        topic_labels = observation.conversation.get("current_topic_labels", []) if observation.conversation else []
        for message in messages:
            if message.text in self.recent_texts:
                continue
            if len(message.text.strip()) < 4:
                continue
            if message.username in seen_users:
                continue
            if relevant_chatters and message.username.lower() not in relevant_chatters:
                continue
            min_gap = 4 if message.username in followup_targets else 10
            if now - self.user_last_spoke_at.get(message.username, 0.0) < min_gap:
                continue
            chatter = next((item for item in self.personality.roster() if item["username"] == message.username), None)
            if chatter and topic_labels:
                interests = {item.lower() for item in chatter.get("interests", [])}
                if not interests.intersection({label.lower() for label in topic_labels}) and message.username not in followup_targets:
                    continue
            seen_users.add(message.username)
            filtered.append(message)
        if followup_targets and not any(msg.username in followup_targets for msg in filtered):
            for message in messages:
                if message.username in followup_targets and message.text not in self.recent_texts:
                    filtered.insert(0, message)
                    break
        deduped: list[ChatterMessage] = []
        used_users: set[str] = set()
        for message in filtered:
            if message.username in used_users:
                continue
            used_users.add(message.username)
            deduped.append(message)
        return deduped[: self.config.runtime.max_messages_per_turn]

    def _followup_targets(self, observation: Observation) -> list[str]:
        if not observation.transcript.text:
            return []
        transcript_lower = observation.transcript.text.lower()
        roster_names = [item["username"] for item in self.personality.roster()]
        explicit = [name for name in roster_names if name.lower() in transcript_lower]
        if explicit:
            return explicit[:2]
        return list(dict.fromkeys(reversed(self.recent_speakers)))[:2]

    def _remember_observation(self, observation: Observation) -> None:
        focus = observation.focus
        if focus.app_name != "unknown":
            self.memory.remember("app_focus", f"{focus.app_name} | {focus.window_title}")
        if observation.screen.ocr_text and observation.conversation.get("source_confidence", {}).get("ocr", 0.0) >= 0.5:
            self.memory.remember("screen_text", observation.screen.ocr_text[:220])
        if observation.transcript.text and observation.conversation.get("source_confidence", {}).get("microphone", 0.0) >= 0.55:
            self.memory.remember("spoken_words", observation.transcript.text[:220])
        if observation.system_audio.text and observation.conversation.get("source_confidence", {}).get("system_audio", 0.0) >= 0.65:
            self.memory.remember("system_audio_words", observation.system_audio.text[:220])
        if observation.conversation:
            topic = observation.conversation.get("current_topic", "")
            if topic and observation.conversation.get("current_topic_score", 0.0) >= 0.45:
                self.memory.remember("topic", topic)
            labels = ", ".join(observation.conversation.get("current_topic_labels", []))
            if labels:
                self.memory.remember("topic_labels", labels)
        for event in observation.events:
            self.memory.remember("event", f"{event.kind} | {event.detail[:140]}")

    def _should_generate(self, observation: Observation) -> bool:
        now = time.time()
        cooldown = self._cooldown_seconds(observation)
        convo_should_reply = observation.conversation.get("should_reply", False) if observation.conversation else False
        direct_address_score = observation.conversation.get("direct_address_score", 0.0) if observation.conversation else 0.0
        if observation.transcript.text and direct_address_score >= 0.3:
            return now - self.last_message_at >= max(2, cooldown // 3)
        if observation.transcript.text:
            return now - self.last_message_at >= max(3, cooldown // 2)
        if now - self.last_message_at < cooldown:
            return False
        if convo_should_reply and observation.conversation.get("current_topic_score", 0.0) >= 0.4:
            return True
        if any(event.kind in {"STREAMER_QUESTION", "APP_SWITCH", "LIKELY_FRICTION", "NEW_VISIBLE_TEXT", "STREAMER_SPOKE", "CHAT_DIRECTED_SPEECH"} for event in observation.events):
            return True
        return self._focus_signature(observation) != self.last_focus_signature

    def _cooldown_seconds(self, observation: Observation) -> int:
        mode = self.config.runtime.cadence_mode
        if mode == "active":
            return max(7, self.config.runtime.chatter_cooldown_seconds - 7)
        if mode == "calm":
            return self.config.runtime.chatter_cooldown_seconds + 10
        if any(event.kind in {"LIKELY_FRICTION", "STREAMER_QUESTION", "STREAMER_SPOKE", "CHAT_DIRECTED_SPEECH"} for event in observation.events):
            return max(5, self.config.runtime.chatter_cooldown_seconds - 8)
        return self.config.runtime.chatter_cooldown_seconds

    def _focus_signature(self, observation: Observation) -> str:
        return f"{observation.focus.app_name}|{observation.focus.window_title}"

    def _reason(self, observation: Observation, source: str) -> str:
        if observation.transcript.text:
            return f"mic_transcript:{source}"
        if observation.events:
            return f"event_reaction:{source}"
        if observation.screen.ocr_text:
            return f"visible_text_reaction:{source}"
        return f"focus_change:{source}"
