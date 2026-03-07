from __future__ import annotations

import json
from pathlib import Path

from ai_chatter.models import ChatterMessage, MemoryItem, utc_now_iso


class MemoryStore:
    def __init__(self, path: Path, limit: int) -> None:
        self.path = path
        self.limit = limit
        self.items: list[MemoryItem] = []
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8") or "[]")
        except json.JSONDecodeError:
            raw = []
        self.items = [MemoryItem(**item) for item in raw if isinstance(item, dict)]

    def remember(self, kind: str, value: str) -> None:
        clean = value.strip()
        if not clean:
            return
        if any(item.kind == kind and item.value == clean for item in self.items[-20:]):
            return
        self.items.append(MemoryItem(kind=kind, value=clean))
        self.items = self.items[-self.limit :]
        self._save()

    def recent(self, count: int = 8) -> list[MemoryItem]:
        return self.items[-count:]

    def recent_by_kind(self, kind: str, count: int = 8) -> list[MemoryItem]:
        return [item for item in self.items if item.kind == kind][-count:]

    def _save(self) -> None:
        self.path.write_text(
            json.dumps([item.to_dict() for item in self.items], indent=2),
            encoding="utf-8",
        )


class JsonlLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, payload: dict) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")


class ChatLog(JsonlLog):
    def append_message(self, message: ChatterMessage) -> None:
        self.append(message.to_dict())


class PermissionStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("{}", encoding="utf-8")

    def load(self) -> dict:
        try:
            return json.loads(self.path.read_text(encoding="utf-8") or "{}")
        except json.JSONDecodeError:
            return {}

    def get(self, name: str, default: str = "ask") -> str:
        state = self.load().get(name, {})
        return state.get("state", default)

    def set(self, name: str, state: str, updated_at: str) -> None:
        payload = self.load()
        payload[name] = {"state": state, "updated_at": updated_at}
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class RuntimeStateStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, payload: dict) -> None:
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class ArtifactStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def reserve_path(self, prefix: str, suffix: str) -> Path:
        stamp = utc_now_iso().replace(":", "-")
        return self.root / f"{stamp}_{prefix}{suffix}"
