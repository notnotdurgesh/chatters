from __future__ import annotations

import json
from pathlib import Path

from ai_chatter.config import OutputConfig
from ai_chatter.models import ChatterMessage, Observation


class OutputRouter:
    def __init__(self, config: OutputConfig) -> None:
        self.config = config
        self.text_path = Path(config.text_output_path)
        self.json_path = Path(config.json_output_path)
        self.text_path.parent.mkdir(parents=True, exist_ok=True)
        self.json_path.parent.mkdir(parents=True, exist_ok=True)

    def publish(self, messages: list[ChatterMessage], observation: Observation) -> None:
        payload = {
            "messages": [message.to_dict() for message in messages],
            "app": observation.focus.app_name,
            "window_title": observation.focus.window_title,
            "events": [event.to_dict() for event in observation.events],
            "conversation": observation.conversation,
            "screen": observation.screen.__dict__,
            "microphone": observation.transcript.__dict__,
            "system_audio": observation.system_audio.__dict__,
            "notes": observation.notes,
        }
        if self.config.mode in {"console", "file", "both"}:
            joined = "\n".join(f"{message.username or message.author}: {message.text}" for message in messages)
            self.text_path.write_text(joined, encoding="utf-8")
            self.json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
