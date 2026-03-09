from __future__ import annotations

from ai_chatter.models import ChatterMessage, Observation


class Dashboard:
    def render(self, observation: Observation, messages: list[ChatterMessage], provider_error: str, pending_count: int = 0) -> str:
        app = observation.focus.app_name or "unknown"
        title = observation.focus.window_title or "none"
        transcript = observation.transcript.text if observation.transcript.text else "none"
        stt_source = observation.transcript.source or "none"
        events = ", ".join(event.kind for event in observation.events[:5]) or "none"
        latest = " | ".join(f"{m.username}: {m.text}" for m in messages[:2]) or "none"
        error = provider_error or "none"
        changed = ", ".join(observation.changed_channels[:6]) or "none"
        return (
            "[AI CHATTER STATUS]\n"
            f"context_version: {observation.context_version}\n"
            f"changed: {changed}\n"
            f"app: {app}\n"
            f"title: {title}\n"
            f"events: {events}\n"
            f"transcript: {transcript}\n"
            f"stt_source: {stt_source}\n"
            f"replies: {latest}\n"
            f"pending: {pending_count}\n"
            f"provider_error: {error}\n"
        )
