from __future__ import annotations

import json
from pathlib import Path

from ai_chatter.config import CHATTERS_PATH, PersonaConfig


class PersonalityEngine:
    def __init__(self, roster_path: Path = CHATTERS_PATH) -> None:
        self.roster_path = roster_path
        self.chatters = self._normalize_chatters(json.loads(self.roster_path.read_text(encoding="utf-8")))
        self.topic_keywords = {
            "games": ["game", "match", "rank", "aim", "boss", "fps", "queue", "loadout", "clutch", "spawn", "round", "level", "fight", "enemy", "win", "lose"],
            "drama": ["drama", "beef", "exposed", "controversy", "crazy", "wild", "clip", "react", "youtube", "xqc", "tweet", "cancel", "story", "tea"],
            "setup": ["obs", "scene", "mic", "audio", "capture", "webcam", "settings", "lag", "bitrate", "overlay", "setup", "browser source", "discord", "monitor"],
            "tech": ["code", "python", "build", "error", "debug", "terminal", "repo", "commit", "api", "model", "script"],
            "social": ["chat", "guys", "yall", "you all", "someone", "anyone", "what do you think", "should i", "did you see", "tell me"],
            "reaction": ["watching", "video", "song", "movie", "clip", "trailer", "stream", "sound", "he said", "she said"],
        }

    def _normalize_chatters(self, payload: list[dict]) -> list[dict]:
        normalized: list[dict] = []
        for item in payload:
            normalized.append(
                {
                    "username": item.get("username", "regular"),
                    "archetype": item.get("archetype", "regular viewer"),
                    "voice": item.get("voice", "natural, chat-like"),
                    "quirks": item.get("quirks", []),
                    "interests": item.get("interests", ["social"]),
                    "avoids": item.get("avoids", []),
                    "activity_weight": float(item.get("activity_weight", 1.0)),
                    "reply_style": item.get("reply_style", "reactive, brief"),
                }
            )
        return normalized

    def roster(self) -> list[dict]:
        return self.chatters

    def system_prompt(self, persona: PersonaConfig) -> str:
        return (
            f"You are simulating a live Twitch-style chat room, not a single assistant. "
            f"Overall room identity: {persona.name}. Role: {persona.role}. Style: {persona.style}. "
            f"Humor: {persona.humor}. Energy: {persona.energy}. "
            f"Boundaries: {' '.join(persona.boundaries)}"
        )

    def topic_labels_for_text(self, text: str) -> list[str]:
        lowered = (text or "").lower()
        if not lowered:
            return []
        scores: dict[str, int] = {}
        for label, keywords in self.topic_keywords.items():
            score = sum(1 for keyword in keywords if keyword in lowered)
            if score:
                scores[label] = score
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return [label for label, _ in ranked[:3]]

    def select_relevant_chatters(self, topic_labels: list[str], likely_targets: list[str], count: int = 4) -> list[dict]:
        weighted: list[tuple[float, dict]] = []
        target_set = {name.lower() for name in likely_targets}
        label_set = {label.lower() for label in topic_labels}
        for chatter in self.chatters:
            score = float(chatter.get("activity_weight", 1.0))
            interests = {item.lower() for item in chatter.get("interests", [])}
            if label_set:
                overlap = len(interests & label_set)
                score += overlap * 1.35
            if chatter["username"].lower() in target_set:
                score += 2.0
            weighted.append((score, chatter))
        weighted.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in weighted[:count]]
