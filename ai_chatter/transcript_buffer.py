from __future__ import annotations

from dataclasses import dataclass
import time

from ai_chatter.models import TranscriptContext


@dataclass
class TranscriptAssembler:
    continuation_window_seconds: float = 18.0
    max_combined_chars: int = 320

    def __post_init__(self) -> None:
        self._last_text = ""
        self._last_at = 0.0

    def merge(self, transcript: TranscriptContext) -> TranscriptContext:
        text = (transcript.text or "").strip()
        if not text:
            return transcript
        now = time.time()
        if self._should_merge(text, now):
            text = self._combine(self._last_text, text)
        self._last_text = text
        self._last_at = now
        return TranscriptContext(text=text[: self.max_combined_chars], source=transcript.source, collected_at=transcript.collected_at)

    def _should_merge(self, text: str, now: float) -> bool:
        if not self._last_text:
            return False
        if now - self._last_at > self.continuation_window_seconds:
            return False
        previous = self._last_text.strip()
        if previous.endswith((".", "?", "!")):
            return False
        return True

    def _combine(self, previous: str, current: str) -> str:
        prev = previous.strip()
        curr = current.strip()
        if not prev:
            return curr
        if not curr:
            return prev
        if curr.lower() in prev.lower():
            return prev
        overlap = self._overlap_suffix_prefix(prev.lower(), curr.lower())
        if overlap >= 6:
            combined = prev + curr[overlap:]
        else:
            combined = f"{prev} {curr}"
        return " ".join(combined.split())

    def _overlap_suffix_prefix(self, previous: str, current: str) -> int:
        max_size = min(len(previous), len(current), 60)
        for size in range(max_size, 0, -1):
            if previous.endswith(current[:size]):
                return size
        return 0
