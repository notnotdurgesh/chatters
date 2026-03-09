from __future__ import annotations

from dataclasses import dataclass

from ai_chatter.models import Event, Observation


@dataclass
class EventState:
    last_focus_signature: str = ""
    quiet_ticks: int = 0
    repeated_app_ticks: int = 0


class EventDetector:
    def __init__(self) -> None:
        self.state = EventState()

    def detect(self, observation: Observation) -> Observation:
        events: list[Event] = []
        focus_signature = f"{observation.focus.app_name}|{observation.focus.window_title}"
        if focus_signature != self.state.last_focus_signature and observation.focus.window_title:
            events.append(Event(kind="APP_SWITCH", detail=focus_signature))
            self.state.last_focus_signature = focus_signature
            self.state.repeated_app_ticks = 0
            self.state.quiet_ticks = 0
        else:
            self.state.repeated_app_ticks += 1
            if self.state.repeated_app_ticks >= 3 and observation.focus.window_title:
                events.append(Event(kind="DEEP_FOCUS", detail=focus_signature))

        transcript_text = observation.transcript.text.strip()
        if transcript_text:
            events.append(Event(kind="STREAMER_SPOKE", detail=transcript_text[:180]))
            lowered = transcript_text.lower()
            if "?" in transcript_text:
                events.append(Event(kind="STREAMER_QUESTION", detail=transcript_text[:180]))
            if self._looks_chat_directed(lowered):
                events.append(Event(kind="CHAT_DIRECTED_SPEECH", detail=transcript_text[:180]))
            if any(word in lowered for word in ["wait", "hold on", "what", "why", "bro", "stuck", "scuffed", "broken"]):
                events.append(Event(kind="LIKELY_FRICTION", detail=transcript_text[:180]))
            self.state.quiet_ticks = 0
        else:
            self.state.quiet_ticks += 1
            if self.state.quiet_ticks >= 3 and self.state.quiet_ticks < 60:
                # Roughly 3-60 ticks = 1 to 15 seconds of quiet
                events.append(Event(kind="QUIET_STRETCH", detail=f"{self.state.quiet_ticks} low-activity ticks"))
            elif self.state.quiet_ticks >= 600:
                # Roughly 2-3 minutes of dead silence and no window changes
                events.append(Event(kind="STREAMER_AFK", detail="Streamer appears away from keyboard"))

        if observation.focus.app_name == "obs64.exe":
            events.append(Event(kind="SETUP_MODE", detail="OBS is focused"))

        observation.events = events
        return observation

    def _looks_chat_directed(self, lowered: str) -> bool:
        phrases = [
            "chat ", "chat,", "chat.", "bro chat", "chat look", "you guys", "you all", "yall", "what do you think",
            "should i", "should we", "can yall hear", "can you hear", "did you see", "did yall see", "tell me",
            "let me know", "is this working", "which one", "anyone know", "someone tell me", "help me out"
        ]
        if any(phrase in lowered for phrase in phrases):
            return True
        if any(token in lowered for token in ["anyone", "somebody", "someone"]) and any(token in lowered for token in ["know", "hear", "see", "think", "tell"]):
            return True
        return False
