from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from ai_chatter.brain import ChatterBrain
from ai_chatter.config import PERMISSIONS_PATH, load_config
from ai_chatter.conversation import ConversationManager
from ai_chatter.dashboard import Dashboard
from ai_chatter.events import EventDetector
from ai_chatter.models import utc_now_iso
from ai_chatter.output import OutputRouter
from ai_chatter.persistence import ChatLog, JsonlLog, MemoryStore, PermissionStore, RuntimeStateStore
from ai_chatter.personality import PersonalityEngine
from ai_chatter.provider import GeminiClient
from ai_chatter.sensors import Observer
from ai_chatter.transcription import MicrophoneTranscriber, SystemAudioTranscriber


try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def _safe_print(text: str) -> None:
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        cleaned = text.encode("ascii", errors="replace").decode("ascii")
        print(cleaned, flush=True)


def _resolve_permission(store: PermissionStore, name: str, configured_default: str, prompt: str) -> bool:
    state = store.get(name, configured_default)
    if state == "allow":
        return True
    if state == "deny":
        return False
    try:
        reply = input(prompt).strip().lower()
    except EOFError:
        reply = ""
    allowed = reply in {"y", "yes"}
    store.set(name, "allow" if allowed else "deny", utc_now_iso())
    return allowed


def run_loop(ticks: int | None) -> int:
    config = load_config()
    permission_store = PermissionStore(Path(PERMISSIONS_PATH))
    engine_log = JsonlLog(Path(config.runtime.engine_log_path))
    screen_allowed = _resolve_permission(permission_store, "screen_observation", config.permissions.screen_observation, "Allow screenshot and focused-app observation for the AI chatter? [y/N]: ")
    mic_allowed = _resolve_permission(permission_store, "microphone_capture", config.permissions.microphone_capture, "Allow microphone capture and transcription for the AI chatter? [y/N]: ")
    system_audio_allowed = _resolve_permission(permission_store, "system_audio_capture", config.permissions.system_audio_capture, "Allow system audio capture and transcription for the AI chatter? [y/N]: ")

    config.runtime.screenshot_enabled = config.runtime.screenshot_enabled and screen_allowed
    config.microphone.enabled = mic_allowed
    config.system_audio.enabled = system_audio_allowed

    engine_log.append({
        "ts": utc_now_iso(),
        "stage": "startup",
        "permissions": {
            "screen_observation": screen_allowed,
            "microphone_capture": mic_allowed,
            "system_audio_capture": system_audio_allowed,
        },
        "provider_model": config.provider.model,
    })

    memory = MemoryStore(Path(config.runtime.memory_path), config.runtime.memory_limit)
    chat_log = ChatLog(Path(config.runtime.response_log_path))
    transcript_log = JsonlLog(Path(config.runtime.transcript_log_path))
    runtime_state = RuntimeStateStore(Path(config.runtime.runtime_state_path))
    output_router = OutputRouter(config.output)
    personality = PersonalityEngine()
    conversation = ConversationManager(personality)
    provider = GeminiClient(config, personality)
    observer = Observer(config.runtime)
    mic_transcriber = MicrophoneTranscriber(config.microphone)
    system_audio_transcriber = SystemAudioTranscriber(config.system_audio)
    event_detector = EventDetector()
    dashboard = Dashboard()
    brain = ChatterBrain(config, memory, personality, provider)

    count = 0
    while ticks is None or count < ticks:
        tick_started = utc_now_iso()
        mic_transcript = mic_transcriber.collect()
        system_audio = system_audio_transcriber.collect()
        transcript_log.append({
            "ts": tick_started,
            "channel": "microphone",
            "artifact_path": mic_transcriber.last_artifact_path,
            **mic_transcript.__dict__,
        })
        transcript_log.append({
            "ts": tick_started,
            "channel": "system_audio",
            "artifact_path": system_audio_transcriber.last_artifact_path,
            **system_audio.__dict__,
        })
        engine_log.append({
            "ts": tick_started,
            "stage": "transcription",
            "microphone": {"source": mic_transcript.source, "text": mic_transcript.text, "artifact_path": mic_transcriber.last_artifact_path},
            "system_audio": {"source": system_audio.source, "text": system_audio.text, "artifact_path": system_audio_transcriber.last_artifact_path},
        })
        observation = observer.collect(transcript=mic_transcript, system_audio=system_audio)
        engine_log.append({
            "ts": utc_now_iso(),
            "stage": "observation",
            "focus": observation.focus.__dict__,
            "screen": observation.screen.__dict__,
            "notes": observation.notes,
        })
        observation = event_detector.detect(observation)
        engine_log.append({
            "ts": utc_now_iso(),
            "stage": "events",
            "events": [event.to_dict() for event in observation.events],
        })
        observation.conversation = conversation.update(observation, brain.recent_speakers).to_dict()
        engine_log.append({
            "ts": utc_now_iso(),
            "stage": "conversation",
            "conversation": observation.conversation,
        })
        messages = brain.process(observation)
        if messages:
            for message in messages:
                _safe_print(f"{message.username}: {message.text}")
                chat_log.append_message(message)
            output_router.publish(messages, observation)
            engine_log.append({
                "ts": utc_now_iso(),
                "stage": "publish",
                "messages": [message.to_dict() for message in messages],
                "pending_messages": len(brain.pending_messages),
            })
        elif brain.last_provider_error and count == 0:
            _safe_print(brain.last_provider_error)
            engine_log.append({
                "ts": utc_now_iso(),
                "stage": "provider_error",
                "error": brain.last_provider_error,
            })
        else:
            engine_log.append({
                "ts": utc_now_iso(),
                "stage": "idle",
                "pending_messages": len(brain.pending_messages),
                "provider_error": brain.last_provider_error,
            })

        status_block = dashboard.render(observation, messages, brain.last_provider_error, pending_count=len(brain.pending_messages))
        if config.runtime.dashboard_enabled:
            _safe_print(status_block)

        runtime_state.write({
            "updated_at": utc_now_iso(),
            "app": observation.focus.app_name,
            "window_title": observation.focus.window_title,
            "screen": observation.screen.__dict__,
            "events": [event.to_dict() for event in observation.events],
            "conversation": observation.conversation,
            "mic_transcript": observation.transcript.text,
            "system_audio_transcript": observation.system_audio.text,
            "transcript_source": observation.transcript.source,
            "system_audio_source": observation.system_audio.source,
            "mic_artifact_path": mic_transcriber.last_artifact_path,
            "system_audio_artifact_path": system_audio_transcriber.last_artifact_path,
            "messages": [message.to_dict() for message in messages],
            "pending_messages": len(brain.pending_messages),
            "provider_error": brain.last_provider_error,
            "dashboard": status_block,
        })
        count += 1
        time.sleep(config.runtime.tick_seconds)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Local Gemini-based AI chatter for stream accompaniment.")
    parser.add_argument("--ticks", type=int, default=1, help="Number of observer ticks to run. Use 0 or negative to run forever.")
    args = parser.parse_args()
    ticks = None if args.ticks <= 0 else args.ticks
    try:
        return run_loop(ticks)
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        return 130
