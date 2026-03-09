from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime


def utc_now_iso() -> str:
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


@dataclass
class FocusContext:
    app_name: str = "unknown"
    window_title: str = ""
    pid: int = 0
    collected_at: str = field(default_factory=utc_now_iso)


@dataclass
class ScreenContext:
    screenshot_path: str = ""
    collected_at: str = field(default_factory=utc_now_iso)

@dataclass
class CameraContext:
    image_path: str = ""
    collected_at: str = field(default_factory=utc_now_iso)


@dataclass
class TranscriptContext:
    text: str = ""
    source: str = ""
    artifact_path: str = ""
    collected_at: str = field(default_factory=utc_now_iso)


@dataclass
class Event:
    kind: str
    detail: str
    collected_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Observation:
    focus: FocusContext
    screen: ScreenContext
    camera: CameraContext = field(default_factory=CameraContext)
    transcript: TranscriptContext = field(default_factory=TranscriptContext)
    system_audio: TranscriptContext = field(default_factory=TranscriptContext)
    notes: list[str] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    conversation: dict = field(default_factory=dict)
    changed_channels: list[str] = field(default_factory=list)
    channel_updated_at: dict[str, str] = field(default_factory=dict)
    context_version: int = 0
    collected_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class MemoryItem:
    kind: str
    value: str
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ChatterMessage:
    author: str
    text: str
    reason: str
    username: str = ""
    persona: str = ""
    created_at: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> dict:
        return asdict(self)
