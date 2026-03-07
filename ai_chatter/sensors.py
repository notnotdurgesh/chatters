from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import wave

from ai_chatter.config import RuntimeConfig
from ai_chatter.models import FocusContext, Observation, ScreenContext, TranscriptContext
from ai_chatter.persistence import ArtifactStore

import ctypes
from ctypes import wintypes

user32 = ctypes.WinDLL("user32", use_last_error=True)


class FocusSensor:
    def collect(self) -> FocusContext:
        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return FocusContext()
        length = user32.GetWindowTextLengthW(hwnd)
        buffer = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buffer, length + 1)
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        app_name = self._lookup_process_name(pid.value)
        return FocusContext(app_name=app_name, window_title=buffer.value, pid=pid.value)

    def _lookup_process_name(self, pid: int) -> str:
        if pid <= 0:
            return "unknown"
        try:
            result = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], check=False, capture_output=True, text=True, timeout=5)
        except OSError:
            return "unknown"
        line = result.stdout.strip().splitlines()
        if not line:
            return "unknown"
        first = line[0].strip().strip('"')
        return first.split('","')[0].lower() if first else "unknown"


class ScreenSensor:
    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self.last_screenshot_at = 0.0
        self.screen_store = ArtifactStore(Path(config.screenshot_archive_dir))
        self.ocr_store = ArtifactStore(Path(config.ocr_archive_dir))

    def collect(self) -> ScreenContext:
        path = Path(self.config.screenshot_path)
        if not self.config.screenshot_enabled:
            return ScreenContext(screenshot_path=str(path))
        now = time.time()
        should_capture = now - self.last_screenshot_at >= self.config.screenshot_interval_seconds
        if should_capture:
            self._capture_screen(path)
            self.last_screenshot_at = now
        ocr_text = ""
        if self.config.ocr_enabled and path.exists():
            ocr_text = self._run_ocr(path)
        return ScreenContext(screenshot_path=str(path), ocr_text=ocr_text)

    def _capture_screen(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = Path(tempfile.gettempdir()) / f"{path.stem}.bmp"
        script = (
            "Add-Type -AssemblyName System.Windows.Forms;"
            "Add-Type -AssemblyName System.Drawing;"
            "$bounds=[System.Windows.Forms.Screen]::PrimaryScreen.Bounds;"
            "$bmp=New-Object System.Drawing.Bitmap($bounds.Width,$bounds.Height);"
            "$gfx=[System.Drawing.Graphics]::FromImage($bmp);"
            "$gfx.CopyFromScreen($bounds.Location,[System.Drawing.Point]::Empty,$bounds.Size);"
            f"$bmp.Save('{temp}',[System.Drawing.Imaging.ImageFormat]::Bmp);"
            "$gfx.Dispose();"
            "$bmp.Dispose();"
        )
        subprocess.run(["powershell", "-NoProfile", "-Command", script], check=False, capture_output=True, text=True, timeout=15)
        if temp.exists():
            shutil.copyfile(temp, path)
            archive_path = self.screen_store.reserve_path("screen", path.suffix or ".png")
            shutil.copyfile(temp, archive_path)
            temp.unlink(missing_ok=True)

    def _run_ocr(self, image_path: Path) -> str:
        output_base = image_path.with_suffix("")
        result = subprocess.run([self.config.tesseract_cmd, str(image_path), str(output_base)], check=False, capture_output=True, text=True, timeout=20)
        txt_path = output_base.with_suffix(".txt")
        if result.returncode != 0 or not txt_path.exists():
            return ""
        text = txt_path.read_text(encoding="utf-8", errors="ignore")[: self.config.ocr_char_limit].strip()
        archive_path = self.ocr_store.reserve_path("ocr", ".txt")
        archive_path.write_text(text, encoding="utf-8")
        txt_path.unlink(missing_ok=True)
        return text


class Observer:
    def __init__(self, config: RuntimeConfig) -> None:
        self.focus = FocusSensor()
        self.screen = ScreenSensor(config)

    def collect(self, transcript: TranscriptContext | None = None, system_audio: TranscriptContext | None = None) -> Observation:
        focus = self.focus.collect()
        screen = self.screen.collect()
        transcript = transcript or TranscriptContext()
        system_audio = system_audio or TranscriptContext()
        notes = []
        if focus.window_title:
            notes.append(f"Focused on {focus.app_name}: {focus.window_title}")
        if screen.ocr_text:
            notes.append(f"OCR excerpt: {screen.ocr_text[:160]}")
        if transcript.text:
            notes.append(f"Mic transcript: {transcript.text[:160]}")
        if system_audio.text:
            notes.append(f"System audio transcript: {system_audio.text[:160]}")
        return Observation(focus=focus, screen=screen, transcript=transcript, system_audio=system_audio, notes=notes)


def save_wav(path: Path, pcm_float, sample_rate_hz: int) -> None:
    import numpy as np  # type: ignore

    mono = np.squeeze(pcm_float)
    mono = np.clip(mono, -1.0, 1.0)
    pcm16 = (mono * 32767.0).astype("int16")
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate_hz)
        wav_file.writeframes(pcm16.tobytes())
