from __future__ import annotations

from dataclasses import asdict, dataclass, field
from collections import deque
import re

from ai_chatter.models import Observation
from ai_chatter.personality import PersonalityEngine


@dataclass
class ConversationSnapshot:
    current_topic: str = ""
    current_topic_score: float = 0.0
    current_topic_labels: list[str] = field(default_factory=list)
    recent_topics: list[str] = field(default_factory=list)
    recent_streamer_lines: list[str] = field(default_factory=list)
    recent_system_audio_lines: list[str] = field(default_factory=list)
    likely_targets: list[str] = field(default_factory=list)
    relevant_chatters: list[str] = field(default_factory=list)
    source_confidence: dict[str, float] = field(default_factory=dict)
    direct_address_score: float = 0.0
    should_reply: bool = False
    reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class ConversationManager:
    def __init__(self, personality: PersonalityEngine) -> None:
        self.personality = personality
        self.topic_history: deque[str] = deque(maxlen=10)
        self.streamer_lines: deque[str] = deque(maxlen=8)
        self.system_audio_lines: deque[str] = deque(maxlen=8)

    def update(self, observation: Observation, recent_speakers: list[str]) -> ConversationSnapshot:
        source_confidence = self._source_confidence(observation)
        topic, topic_score = self._infer_topic(observation, source_confidence)
        topic_labels = self.personality.topic_labels_for_text(" ".join([
            topic,
            observation.focus.window_title,
            observation.transcript.text,
            observation.system_audio.text,
            observation.screen.ocr_text,
        ]))
        if topic and topic_score >= 0.45 and (not self.topic_history or self.topic_history[-1] != topic):
            self.topic_history.append(topic)

        transcript = observation.transcript.text.strip()
        if transcript:
            self.streamer_lines.append(transcript)
        system_audio = observation.system_audio.text.strip()
        if system_audio:
            self.system_audio_lines.append(system_audio)

        direct_address_score = self._direct_address_score(transcript)
        likely_targets = self._detect_targets(transcript, recent_speakers, direct_address_score)
        relevant_chatters = [item["username"] for item in self.personality.select_relevant_chatters(topic_labels, likely_targets)]
        should_reply, reason = self._should_reply(observation, likely_targets, source_confidence, topic_score, direct_address_score)
        return ConversationSnapshot(
            current_topic=topic,
            current_topic_score=topic_score,
            current_topic_labels=topic_labels,
            recent_topics=list(self.topic_history),
            recent_streamer_lines=list(self.streamer_lines),
            recent_system_audio_lines=list(self.system_audio_lines),
            likely_targets=likely_targets,
            relevant_chatters=relevant_chatters,
            source_confidence=source_confidence,
            direct_address_score=direct_address_score,
            should_reply=should_reply,
            reason=reason,
        )

    def _source_confidence(self, observation: Observation) -> dict[str, float]:
        mic = self._text_confidence(observation.transcript.text, base=0.95)
        system = self._text_confidence(observation.system_audio.text, base=0.72)
        ocr = self._text_confidence(observation.screen.ocr_text, base=0.62)
        title = self._text_confidence(observation.focus.window_title, base=0.58)
        return {
            "microphone": mic,
            "system_audio": system,
            "ocr": ocr,
            "window_title": title,
        }

    def _text_confidence(self, text: str, base: float) -> float:
        clean = (text or "").strip()
        if not clean:
            return 0.0
        score = base
        if len(clean) < 5:
            score -= 0.28
        if len(clean.split()) >= 4:
            score += 0.08
        if re.search(r"[^a-zA-Z0-9\s\-\?\!'.,:/]", clean):
            score -= 0.08
        if clean.isupper() and len(clean) > 10:
            score -= 0.05
        return max(0.0, min(1.0, score))

    def _infer_topic(self, observation: Observation, source_confidence: dict[str, float]) -> tuple[str, float]:
        candidates = [
            (observation.transcript.text, source_confidence.get("microphone", 0.0)),
            (observation.system_audio.text, source_confidence.get("system_audio", 0.0)),
            (observation.screen.ocr_text, source_confidence.get("ocr", 0.0)),
            (observation.focus.window_title, source_confidence.get("window_title", 0.0)),
        ]
        best_text = ""
        best_score = 0.0
        for candidate, weight in candidates:
            text = (candidate or "").strip()
            if not text or weight <= 0.0:
                continue
            parts = re.split(r"[-:|,\n]", text)
            for part in parts:
                clean = part.strip()
                if len(clean) < 6:
                    continue
                score = weight + min(len(clean) / 120.0, 0.2)
                if score > best_score:
                    best_text = clean[:120]
                    best_score = score
        return best_text, max(0.0, min(1.0, best_score))

    def _direct_address_score(self, transcript: str) -> float:
        if not transcript:
            return 0.0
        lowered = transcript.lower().strip()
        score = 0.0
        phrase_hits = [
            "chat ", "chat,", "chat.", "you guys", "yall", "you all", "what do you think", "what do y'all think",
            "should i", "do i", "can i", "can someone", "tell me", "let me know", "did you see", "did yall see",
            "look at this", "look at that", "you hear that", "did you hear", "am i crazy", "bro chat", "chat look",
            "we good", "are we good", "is this working", "can you hear", "can yall hear", "should we", "which one"
        ]
        for phrase in phrase_hits:
            if phrase in lowered:
                score += 0.18
        if transcript.endswith("?"):
            score += 0.12
        if re.search(r"\b(anyone|somebody|someone)\b", lowered):
            score += 0.12
        if re.search(r"\b(think|hear|see|tell|pick|choose|rate|guess|help)\b", lowered):
            score += 0.1
        if re.search(r"\b(should|can|do|is|are|will|would)\s+i\b", lowered):
            score += 0.1
        return max(0.0, min(1.0, score))

    def _detect_targets(self, transcript: str, recent_speakers: list[str], direct_address_score: float) -> list[str]:
        if not transcript:
            return []
        lowered = transcript.lower()
        roster = [item["username"] for item in self.personality.roster()]
        explicit = [name for name in roster if name.lower() in lowered]
        if explicit:
            return explicit[:2]
        if direct_address_score >= 0.3:
            return list(dict.fromkeys(reversed(recent_speakers)))[:3]
        return list(dict.fromkeys(reversed(recent_speakers)))[:2]

    def _should_reply(self, observation: Observation, likely_targets: list[str], source_confidence: dict[str, float], topic_score: float, direct_address_score: float) -> tuple[bool, str]:
        if direct_address_score >= 0.3 and source_confidence.get("microphone", 0.0) >= 0.55:
            return True, "streamer_directed_chat"
        if source_confidence.get("microphone", 0.0) >= 0.65:
            return True, "streamer_spoke"
        if any(event.kind in {"STREAMER_QUESTION", "CHAT_DIRECTED_SPEECH"} for event in observation.events):
            return True, "directed_speech"
        if any(event.kind in {"LIKELY_FRICTION", "NEW_VISIBLE_TEXT", "APP_SWITCH"} for event in observation.events) and topic_score >= 0.45:
            return True, "important_event"
        if source_confidence.get("system_audio", 0.0) >= 0.68 and topic_score >= 0.52:
            return True, "system_audio_context"
        if likely_targets and direct_address_score >= 0.22:
            return True, "followup_target"
        return False, "quiet"
