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
from ai_chatter.generation_pool import GenerationCoordinator
from ai_chatter.live_context import LiveContext
from ai_chatter.models import ChatterMessage, utc_now_iso
from ai_chatter.output import OutputRouter
from ai_chatter.persistence import ChatLog, JsonlLog, MemoryStore, PermissionStore, RuntimeStateStore
from ai_chatter.personality import PersonalityEngine
from ai_chatter.provider import GeminiClient


try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def _safe_print(text: str) -> None:
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        print(text.encode("ascii", errors="replace").decode("ascii"), flush=True)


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


def _console_audio_log(label: str, provider: str, source: str, text: str, artifact_path: str) -> None:
    _safe_print(f"[{label}] provider={provider} source={source or 'none'} artifact={artifact_path or 'none'}")
    if text:
        _safe_print(f"[{label}] transcript={text}")


def _trace(stage: str, **fields: object) -> None:
    parts = [f"[{stage}]"]
    for key, value in fields.items():
        if value is None:
            continue
        if isinstance(value, float):
            value = round(value, 3)
        if isinstance(value, (list, tuple, set)):
            value = ", ".join(str(item) for item in value) if value else "none"
        elif isinstance(value, dict):
            value = ", ".join(f"{k}={v}" for k, v in value.items()) if value else "none"
        elif value == "":
            value = "none"
        parts.append(f"{key}={value}")
    _safe_print(" ".join(parts))


def _trace_context(observation) -> None:
    _trace(
        "CTX",
        version=observation.context_version,
        changed=observation.changed_channels,
        app=observation.focus.app_name or "unknown",
        title=(observation.focus.window_title or "none")[:80],
        screen=observation.screen.screenshot_path or "none",
        camera=observation.camera.image_path or "none",
    )


def _trace_events(observation) -> None:
    _trace(
        "EVENTS",
        count=len(observation.events),
        kinds=[event.kind for event in observation.events],
    )


def _trace_conversation(observation) -> None:
    convo = observation.conversation or {}
    topic = str(convo.get("current_topic", "none"))
    if len(topic) > 40:
        topic = topic[:37] + "..."
    _trace(
        "CONVO",
        topic=topic,
        topic_score=convo.get("current_topic_score", 0.0),
        labels=convo.get("current_topic_labels", []),
        should_reply=convo.get("should_reply", False),
        reason=convo.get("reason", "none"),
        direct_address=convo.get("direct_address_score", 0.0),
        targets=convo.get("likely_targets", []),
        relevant=convo.get("relevant_chatters", []),
    )


def _trace_brain(brain: ChatterBrain) -> None:
    trace = dict(getattr(brain, "last_trace", {}) or {})
    trace.pop("stage", None)
    _trace("BRAIN", **trace)


def _console_context_header(config) -> None:
    if config.microphone.enabled:
        _safe_print(
            f"[MIC] turn-mode provider={config.microphone.provider} "
            f"start={config.microphone.start_speech_seconds}s "
            f"pre_roll={config.microphone.pre_roll_seconds}s "
            f"end_silence={config.microphone.end_silence_seconds}s "
            f"max_turn={config.microphone.max_turn_seconds}s"
        )
    if config.system_audio.enabled:
        _safe_print(
            f"[SYS-AUDIO] live provider={config.system_audio.provider} "
            f"window={config.system_audio.phrase_seconds}s cooldown={config.system_audio.cooldown_seconds}s"
        )
    if config.runtime.screenshot_enabled:
        _safe_print(
            f"[SCREEN] interval={config.runtime.screenshot_interval_seconds}s"
        )
    if config.runtime.camera_enabled:
        _safe_print(
            f"[CAMERA] interval={config.runtime.camera_interval_seconds}s"
        )
    _safe_print(f"[GEN] workers={config.runtime.max_parallel_generations} active_chatters={config.runtime.active_chatter_count}")


def _publish_messages(messages: list[ChatterMessage], observation, chat_log: ChatLog, output_router: OutputRouter, brain: ChatterBrain, engine_log: JsonlLog) -> None:
    if not messages:
        return
    for message in messages:
        _safe_print(f"{message.username}: {message.text}")
        chat_log.append_message(message)
    output_router.publish(messages, observation)
    _trace("PUBLISH", count=len(messages), usernames=[message.username for message in messages], pending=len(brain.pending_messages))
    engine_log.append({
        "ts": utc_now_iso(),
        "stage": "publish",
        "messages": [message.to_dict() for message in messages],
        "pending_messages": len(brain.pending_messages),
    })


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

    memory = MemoryStore(Path(config.runtime.memory_path), config.runtime.memory_limit)
    chat_log = ChatLog(Path(config.runtime.response_log_path))
    transcript_log = JsonlLog(Path(config.runtime.transcript_log_path))
    runtime_state = RuntimeStateStore(Path(config.runtime.runtime_state_path))
    output_router = OutputRouter(config.output)
    personality = PersonalityEngine(
        Path(config.runtime.roster_path),
        Path(config.runtime.generated_roster_path),
        use_ai_roster_agent=(config.provider.name == "gemini"),
    )
    conversation = ConversationManager(personality, config.runtime.active_chatter_count)
    provider = GeminiClient(config, personality)
    coordinator = GenerationCoordinator(provider, memory, max_workers=config.runtime.max_parallel_generations)
    event_detector = EventDetector()
    dashboard = Dashboard()
    brain = ChatterBrain(config, memory, personality, provider)
    live_ctx = LiveContext(config)

    engine_log.append({
        "ts": utc_now_iso(),
        "stage": "startup",
        "permissions": {
            "screen_observation": screen_allowed,
            "microphone_capture": mic_allowed,
            "system_audio_capture": system_audio_allowed,
        },
        "provider_model": config.provider.model,
        "parallel_generations": config.runtime.max_parallel_generations,
    })

    resolved_provider = "ollama" if provider._is_ollama() else config.provider.name
    _trace("BOOT", provider=resolved_provider, model=config.provider.model, screen=screen_allowed, microphone=mic_allowed, system_audio=system_audio_allowed)
    _console_context_header(config)
    live_ctx.start()
    live_ctx.wait_until_ready(timeout=4.0)
    count = 0
    latest_context_version = 0
    try:
        while ticks is None or count < ticks:
            tick_started = utc_now_iso()
            completed_messages: list[ChatterMessage] = []
            completed_results = coordinator.poll_completed()
            for result in completed_results:
                _trace(
                    "GEN-DONE",
                    job=result.job_id,
                    context_version=result.context_version,
                    latency_ms=int((result.finished_at - result.submitted_at) * 1000),
                    raw_messages=len(result.messages),
                    source=result.source,
                    requested=result.requested_usernames,
                    inflight=coordinator.inflight_count(),
                )
                released = brain.accept_generation_result(result, latest_context_version)
                _trace_brain(brain)
                completed_messages.extend(released)

            observation = live_ctx.get_observation()
            latest_context_version = observation.context_version
            _trace("TICK", index=count + 1, context_version=observation.context_version, changed=observation.changed_channels, inflight=coordinator.inflight_count())
            _trace_context(observation)

            if observation.transcript.source:
                _console_audio_log("MIC", config.microphone.provider, observation.transcript.source, observation.transcript.text, observation.transcript.artifact_path or live_ctx.mic_transcriber.last_artifact_path)
                transcript_log.append({
                    "ts": tick_started,
                    "channel": "microphone",
                    "artifact_path": observation.transcript.artifact_path or live_ctx.mic_transcriber.last_artifact_path,
                    **observation.transcript.__dict__,
                })
            if observation.system_audio.source:
                _console_audio_log("SYS-AUDIO", config.system_audio.provider, observation.system_audio.source, observation.system_audio.text, observation.system_audio.artifact_path or live_ctx.sys_transcriber.last_artifact_path)
                transcript_log.append({
                    "ts": tick_started,
                    "channel": "system_audio",
                    "artifact_path": observation.system_audio.artifact_path or live_ctx.sys_transcriber.last_artifact_path,
                    **observation.system_audio.__dict__,
                })

            engine_log.append({
                "ts": tick_started,
                "stage": "context_snapshot",
                "context_version": observation.context_version,
                "changed_channels": observation.changed_channels,
                "inflight_generations": coordinator.inflight_count(),
                "observation": observation.to_dict(),
            })

            observation = event_detector.detect(observation)
            _trace_events(observation)
            observation.conversation = conversation.update(observation, brain.recent_speakers).to_dict()
            _trace_conversation(observation)
            engine_log.append({
                "ts": utc_now_iso(),
                "stage": "conversation",
                "context_version": observation.context_version,
                "conversation": observation.conversation,
            })

            immediate_messages = brain.process(observation)
            _trace_brain(brain)
            for request_info in brain.pending_generation_requests:
                submitted, reason = coordinator.submit(request_info["observation"], request_info["followup_targets"], request_info["requested_usernames"])
                _trace(
                    "GEN-SUBMIT",
                    submitted=submitted,
                    reason=reason,
                    context_version=request_info["context_version"],
                    targets=request_info["followup_targets"],
                    requested=request_info["requested_usernames"],
                    inflight=coordinator.inflight_count(),
                )
                engine_log.append({
                    "ts": utc_now_iso(),
                    "stage": "generation_submit",
                    "submitted": submitted,
                    "reason": reason,
                    "context_version": request_info["context_version"],
                    "followup_targets": request_info["followup_targets"],
                    "requested_usernames": request_info["requested_usernames"],
                    "inflight_generations": coordinator.inflight_count(),
                })

            all_messages = completed_messages + immediate_messages
            if all_messages:
                _publish_messages(all_messages, observation, chat_log, output_router, brain, engine_log)
            elif brain.last_provider_error and count == 0:
                _trace("PROVIDER", error=brain.last_provider_error)
                _safe_print(brain.last_provider_error)
                engine_log.append({"ts": utc_now_iso(), "stage": "provider_error", "error": brain.last_provider_error})
            else:
                _trace("IDLE", pending=len(brain.pending_messages), inflight=coordinator.inflight_count(), provider_error=brain.last_provider_error or "none")
                engine_log.append({
                    "ts": utc_now_iso(),
                    "stage": "idle",
                    "pending_messages": len(brain.pending_messages),
                    "inflight_generations": coordinator.inflight_count(),
                    "provider_error": brain.last_provider_error,
                })

            status_block = dashboard.render(observation, all_messages, brain.last_provider_error, pending_count=len(brain.pending_messages))
            if config.runtime.dashboard_enabled:
                _safe_print(status_block)

            runtime_state.write({
                "updated_at": utc_now_iso(),
                "context": observation.to_dict(),
                "events": [event.to_dict() for event in observation.events],
                "conversation": observation.conversation,
                "messages": [message.to_dict() for message in all_messages],
                "pending_messages": len(brain.pending_messages),
                "inflight_generations": coordinator.inflight_count(),
                "typing_usernames": coordinator.inflight_usernames(),
                "provider_error": brain.last_provider_error,
                "dashboard": status_block,
            })

            count += 1
            elapsed = 0.0
            while elapsed < config.runtime.tick_seconds:
                if live_ctx.has_new_audio():
                    _trace("WAKE", reason="fresh_audio")
                    break
                if coordinator.has_completed():
                    _trace("WAKE", reason="generation_complete")
                    break
                time.sleep(0.15)
                elapsed += 0.15
    finally:
        try:
            live_ctx.stop()
        except Exception:
            pass
        try:
            coordinator.shutdown()
        except Exception:
            pass
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Local AI chatter for stream accompaniment.")
    parser.add_argument("--ticks", type=int, default=1, help="Number of observer ticks to run. Use 0 or negative to run forever.")
    args = parser.parse_args()
    ticks = None if args.ticks <= 0 else args.ticks
    try:
        return run_loop(ticks)
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        return 130
    except Exception as e:
        import traceback
        traceback.print_exc()
        return 1
