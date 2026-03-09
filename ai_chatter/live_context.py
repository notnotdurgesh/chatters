from __future__ import annotations

import threading
import time

from ai_chatter.config import AppConfig
from ai_chatter.models import CameraContext, FocusContext, Observation, ScreenContext, TranscriptContext, utc_now_iso
from ai_chatter.sensors import CameraSensor, FocusSensor, ScreenSensor
from ai_chatter.transcript_buffer import TranscriptAssembler
from ai_chatter.transcription import MicrophoneTranscriber, SystemAudioTranscriber


class LiveContext:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.lock = threading.Lock()
        self.ready = threading.Event()
        self.focus_sensor = FocusSensor()
        self.screen_sensor = ScreenSensor(config.runtime)
        self.camera_sensor = CameraSensor(config.runtime)
        self.mic_transcriber = MicrophoneTranscriber(config.microphone)
        self.sys_transcriber = SystemAudioTranscriber(config.system_audio)
        self.mic_assembler = TranscriptAssembler()
        self.sys_assembler = TranscriptAssembler(continuation_window_seconds=12.0)

        self.current_focus = FocusContext()
        self.current_screen = ScreenContext()
        self.current_camera = CameraContext()
        self.current_mic = TranscriptContext()
        self.current_sys = TranscriptContext()
        self.changed_channels: set[str] = set()
        self.channel_updated_at = {
            "focus": self.current_focus.collected_at,
            "screen": self.current_screen.collected_at,
            "camera": self.current_camera.collected_at,
            "microphone": self.current_mic.collected_at,
            "system_audio": self.current_sys.collected_at,
        }
        self.context_version = 0
        self.last_audio_version = 0
        self.last_consumed_audio_version = 0
        self.running = False
        self.threads: list[threading.Thread] = []

    def start(self) -> None:
        self.running = True
        self._prime_state()
        self.ready.set()
        self.threads = [
            threading.Thread(target=self._poll_focus, daemon=True, name="focus-context"),
            threading.Thread(target=self._poll_screen, daemon=True, name="screen-context"),
            threading.Thread(target=self._poll_camera, daemon=True, name="camera-context"),
            threading.Thread(target=self._poll_mic, daemon=True, name="mic-context"),
            threading.Thread(target=self._poll_system_audio, daemon=True, name="sys-context"),
        ]
        for thread in self.threads:
            thread.start()

    def stop(self) -> None:
        self.running = False
        for thread in self.threads:
            thread.join(timeout=1.0)

    def wait_until_ready(self, timeout: float = 3.0) -> bool:
        return self.ready.wait(timeout)

    def _prime_state(self) -> None:
        focus = self.focus_sensor.collect()
        screen = self.screen_sensor.collect()
        camera = self.camera_sensor.collect() if getattr(self.config.runtime, "camera_enabled", False) else CameraContext()
        with self.lock:
            self.current_focus = focus
            self.current_screen = screen
            self.current_camera = camera
            self._mark_changed("focus", updated_at=focus.collected_at)
            if screen.screenshot_path or screen.ocr_text:
                self._mark_changed("screen", updated_at=screen.collected_at)
            if camera.image_path:
                self._mark_changed("camera", updated_at=camera.collected_at)

    def _mark_changed(self, channel: str, audio: bool = False, updated_at: str = "") -> None:
        self.context_version += 1
        self.changed_channels.add(channel)
        base_channel = channel[:-7] if channel.endswith("_status") else channel
        self.channel_updated_at[base_channel] = updated_at or utc_now_iso()
        if audio:
            self.last_audio_version = self.context_version

    def _poll_focus(self) -> None:
        interval = max(0.2, float(self.config.runtime.focus_interval_seconds))
        while self.running:
            focus = self.focus_sensor.collect()
            with self.lock:
                if (focus.app_name != self.current_focus.app_name) or (focus.window_title != self.current_focus.window_title):
                    self.current_focus = focus
                    self._mark_changed("focus", updated_at=focus.collected_at)
            time.sleep(interval)

    def _poll_screen(self) -> None:
        interval = max(1.0, float(self.config.runtime.screenshot_interval_seconds))
        while self.running:
            screen = self.screen_sensor.collect()
            with self.lock:
                if screen.screenshot_path != self.current_screen.screenshot_path:
                    self.current_screen = screen
                    self._mark_changed("screen", updated_at=screen.collected_at)
            time.sleep(interval)

    def _poll_camera(self) -> None:
        interval = max(1.0, float(getattr(self.config.runtime, "camera_interval_seconds", self.config.runtime.screenshot_interval_seconds)))
        while self.running:
            if not getattr(self.config.runtime, "camera_enabled", False):
                time.sleep(interval)
                continue
            camera = self.camera_sensor.collect()
            with self.lock:
                if camera.image_path != self.current_camera.image_path:
                    self.current_camera = camera
                    self._mark_changed("camera", updated_at=camera.collected_at)
            time.sleep(interval)

    def _poll_mic(self) -> None:
        while self.running:
            transcript = self.mic_assembler.merge(self.mic_transcriber.collect())
            if transcript.text or transcript.source:
                transcript.artifact_path = self.mic_transcriber.last_artifact_path
                with self.lock:
                    self.current_mic = transcript
                    self._mark_changed(
                        "microphone" if transcript.text else "microphone_status",
                        audio=bool(transcript.text),
                        updated_at=transcript.collected_at,
                    )
            time.sleep(0.05)

    def _poll_system_audio(self) -> None:
        while self.running:
            transcript = self.sys_assembler.merge(self.sys_transcriber.collect())
            if transcript.text or transcript.source:
                transcript.artifact_path = self.sys_transcriber.last_artifact_path
                with self.lock:
                    self.current_sys = transcript
                    self._mark_changed(
                        "system_audio" if transcript.text else "system_audio_status",
                        audio=bool(transcript.text),
                        updated_at=transcript.collected_at,
                    )
            time.sleep(0.05)

    def has_new_audio(self) -> bool:
        with self.lock:
            return self.last_audio_version > self.last_consumed_audio_version

    def get_observation(self) -> Observation:
        with self.lock:
            notes: list[str] = []
            if self.current_focus.window_title:
                notes.append(f"Focused on {self.current_focus.app_name}: {self.current_focus.window_title}")
            if self.current_camera.image_path:
                notes.append(f"Camera frame: {self.current_camera.image_path}")
            if self.current_mic.text:
                notes.append(f"Mic transcript: {self.current_mic.text[:160]}")
            elif self.current_mic.source:
                notes.append(f"Mic status: {self.current_mic.source}")
            if self.current_sys.text:
                notes.append(f"System audio transcript: {self.current_sys.text[:160]}")
            elif self.current_sys.source:
                notes.append(f"System audio status: {self.current_sys.source}")

            changed_channels = sorted(self.changed_channels)
            observation = Observation(
                focus=self.current_focus,
                screen=self.current_screen,
                camera=self.current_camera,
                transcript=self.current_mic,
                system_audio=self.current_sys,
                notes=notes,
                changed_channels=changed_channels,
                channel_updated_at=dict(self.channel_updated_at),
                context_version=self.context_version,
                collected_at=utc_now_iso(),
            )

            self.current_mic = TranscriptContext()
            self.current_sys = TranscriptContext()
            self.changed_channels.clear()
            self.last_consumed_audio_version = self.last_audio_version
            return observation
