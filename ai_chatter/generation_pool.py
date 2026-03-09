from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
import threading
import time

from ai_chatter.models import ChatterMessage, Observation
from ai_chatter.persistence import MemoryStore
from ai_chatter.provider import GeminiClient


@dataclass
class GenerationJob:
    job_id: int
    context_version: int
    submitted_at: float
    signature: str
    observation: Observation
    followup_targets: list[str]
    requested_usernames: list[str]


@dataclass
class GenerationResult:
    job_id: int
    context_version: int
    submitted_at: float
    finished_at: float
    signature: str
    observation: Observation
    followup_targets: list[str]
    requested_usernames: list[str]
    messages: list[ChatterMessage]
    source: str


class GenerationCoordinator:
    def __init__(self, provider: GeminiClient, memory: MemoryStore, max_workers: int = 3) -> None:
        self.provider = provider
        self.memory = memory
        self.max_workers = max(1, int(max_workers))
        self.executor = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="gemini-worker")
        self.lock = threading.Lock()
        self.next_job_id = 1
        self.inflight: dict[Future, GenerationJob] = {}
        self.active_signatures: set[str] = set()

    def submit(self, observation: Observation, followup_targets: list[str], requested_usernames: list[str]) -> tuple[bool, str]:
        with self.lock:
            if len(self.inflight) >= self.max_workers:
                return False, "at_capacity"
            signature = self._signature(observation, followup_targets, requested_usernames)
            if signature in self.active_signatures:
                return False, "duplicate_context"
            job = GenerationJob(
                job_id=self.next_job_id,
                context_version=observation.context_version,
                submitted_at=time.time(),
                signature=signature,
                observation=deepcopy(observation),
                followup_targets=list(followup_targets),
                requested_usernames=list(requested_usernames),
            )
            self.next_job_id += 1
            future = self.executor.submit(
                self.provider.generate_chatters,
                job.observation,
                self.memory,
                job.followup_targets,
                job.requested_usernames,
            )
            self.inflight[future] = job
            self.active_signatures.add(signature)
            return True, f"job_{job.job_id}"

    def poll_completed(self) -> list[GenerationResult]:
        finished: list[GenerationResult] = []
        with self.lock:
            completed_futures = [future for future in self.inflight if future.done()]
            for future in completed_futures:
                job = self.inflight.pop(future)
                self.active_signatures.discard(job.signature)
                try:
                    messages, source = future.result()
                except Exception as exc:  # pragma: no cover - defensive fallback
                    messages, source = [], f"generation_worker_error:{exc}"
                finished.append(
                    GenerationResult(
                        job_id=job.job_id,
                        context_version=job.context_version,
                        submitted_at=job.submitted_at,
                        finished_at=time.time(),
                        signature=job.signature,
                        observation=job.observation,
                        followup_targets=job.followup_targets,
                        requested_usernames=job.requested_usernames,
                        messages=messages,
                        source=source,
                    )
                )
        finished.sort(key=lambda item: item.finished_at)
        return finished

    def has_completed(self) -> bool:
        with self.lock:
            return any(future.done() for future in self.inflight)

    def inflight_count(self) -> int:
        with self.lock:
            return len(self.inflight)

    def inflight_usernames(self) -> list[str]:
        """Return usernames currently being generated (for typing indicator)."""
        with self.lock:
            names: list[str] = []
            for job in self.inflight.values():
                names.extend(job.requested_usernames)
            return names

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False, cancel_futures=True)

    def _signature(self, observation: Observation, followup_targets: list[str], requested_usernames: list[str]) -> str:
        transcript = (observation.transcript.text or observation.transcript.source or "none")[:120]
        system_audio = (observation.system_audio.text or observation.system_audio.source or "none")[:120]
        focus = f"{observation.focus.app_name}|{observation.focus.window_title}"[:160]
        targets = ",".join(followup_targets[:3])
        speakers = ",".join(sorted(requested_usernames[:4])) or "none"
        return f"{observation.context_version}|{focus}|{transcript}|{system_audio}|{targets}|{speakers}"
