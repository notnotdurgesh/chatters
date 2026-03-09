from __future__ import annotations

from pathlib import Path
import ctypes
from ctypes import wintypes
import shutil
import subprocess
import tempfile
import time
import wave

from ai_chatter.config import RuntimeConfig
from ai_chatter.models import CameraContext, FocusContext, Observation, ScreenContext, TranscriptContext
from ai_chatter.persistence import ArtifactStore


user32 = ctypes.WinDLL("user32", use_last_error=True)


class CameraSensor:
    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self.last_capture_at = 0.0
        self.store = ArtifactStore(Path(config.camera_archive_dir))
        self.enabled = config.camera_enabled

    def collect(self) -> CameraContext:
        if not self.enabled:
            return CameraContext()
        path = Path(self.config.camera_path)
        interval = max(1.0, float(self.config.camera_interval_seconds))
        now = time.time()
        if now - self.last_capture_at < interval:
            return CameraContext(image_path=str(path) if path.exists() else "")
        try:
            import cv2  # type: ignore
        except ImportError:
            return CameraContext()
        cap = cv2.VideoCapture(0)
        try:
            if not cap.isOpened():
                return CameraContext(image_path=str(path) if path.exists() else "")
            ok, frame = cap.read()
            if not ok:
                return CameraContext(image_path=str(path) if path.exists() else "")
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), frame)
            archive_path = self.store.reserve_path("camera", ".jpg")
            shutil.copyfile(path, archive_path)
            self.last_capture_at = now
            return CameraContext(image_path=str(path))
        finally:
            cap.release()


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
        lines = result.stdout.strip().splitlines()
        if not lines:
            return "unknown"
        first = lines[0].strip().strip('"')
        return first.split('\",\"')[0].lower() if first else "unknown"


class ScreenSensor:
    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self.last_screenshot_at = 0.0
        self.screen_store = ArtifactStore(Path(config.screenshot_archive_dir))

    def collect(self) -> ScreenContext:
        path = Path(self.config.screenshot_path)
        if not self.config.screenshot_enabled:
            return ScreenContext(screenshot_path=str(path))
        now = time.time()
        if now - self.last_screenshot_at >= self.config.screenshot_interval_seconds:
            self._capture_screen(path)
            self.last_screenshot_at = now
        return ScreenContext(screenshot_path=str(path))

    def _capture_screen(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            from PIL import ImageGrab  # type: ignore
            # Capture all screens first
            img = ImageGrab.grab(all_screens=True)
            
            # Detect right-most monitor coordinates
            monitors = []
            def _enum_handler(hmonitor, hdc, rect_ptr, lparam):
                rect = rect_ptr.contents
                monitors.append((rect.left, rect.top, rect.right, rect.bottom))
                return 1
            
            MONITORENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_int, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)
            user32.EnumDisplayMonitors(None, None, MONITORENUMPROC(_enum_handler), 0)
            
            if monitors:
                # Find the monitor with the largest left (X) coordinate (the "right" screen)
                right_monitor = max(monitors, key=lambda m: m[0])
                # ImageGrab.grab(all_screens=True) returns coordinates starting from the virtual screen origin
                # which can be negative if a monitor is to the left of the primary.
                # However, Pillow's crop() expects box = (left, top, right, bottom) in the captured image's coordinate space.
                # Since all_screens starts at the bounding box of all monitors:
                min_x = min(m[0] for m in monitors)
                min_y = min(m[1] for m in monitors)
                
                crop_box = (
                    right_monitor[0] - min_x,
                    right_monitor[1] - min_y,
                    right_monitor[2] - min_x,
                    right_monitor[3] - min_y
                )
                img = img.crop(crop_box)

            # Resize image to maintain a high-quality max width of 2560px
            img.thumbnail((2560, 2560))
            img.save(path, format="JPEG", quality=95)
            
            archive_path = self.screen_store.reserve_path("screen", ".jpg")
            img.save(archive_path, format="JPEG", quality=85)
        except ImportError:
            pass
        except Exception:
            # Fallback to full capture if cropping fails
            try:
                img = ImageGrab.grab(all_screens=True)
                img.thumbnail((2560, 2560))
                img.save(path, format="JPEG", quality=90)
            except:
                pass


class Observer:
    def __init__(self, config: RuntimeConfig) -> None:
        self.focus = FocusSensor()
        self.screen = ScreenSensor(config)
        self.camera = CameraSensor(config)

    def collect(self, transcript: TranscriptContext | None = None, system_audio: TranscriptContext | None = None) -> Observation:
        focus = self.focus.collect()
        screen = self.screen.collect()
        camera = self.camera.collect()
        transcript = transcript or TranscriptContext()
        system_audio = system_audio or TranscriptContext()
        notes: list[str] = []
        if focus.window_title:
            notes.append(f"Focused on {focus.app_name}: {focus.window_title}")
        if focus.window_title:
            notes.append(f"Focused on {focus.app_name}: {focus.window_title}")
        if camera.image_path:
            notes.append(f"Camera frame: {camera.image_path}")
        if transcript.text:
            notes.append(f"Mic transcript: {transcript.text[:160]}")
        if system_audio.text:
            notes.append(f"System audio transcript: {system_audio.text[:160]}")
        return Observation(focus=focus, screen=screen, camera=camera, transcript=transcript, system_audio=system_audio, notes=notes)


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
