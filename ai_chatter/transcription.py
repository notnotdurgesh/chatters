from __future__ import annotations

import time
from pathlib import Path

from ai_chatter.config import MicrophoneConfig, SystemAudioConfig
from ai_chatter.models import TranscriptContext
from ai_chatter.persistence import ArtifactStore
from ai_chatter.sensors import save_wav


class BaseTranscriptionEngine:
    def __init__(self) -> None:
        self.last_artifact_path = ""

    def collect(self) -> TranscriptContext:
        raise NotImplementedError


class NullTranscriptionEngine(BaseTranscriptionEngine):
    def collect(self) -> TranscriptContext:
        self.last_artifact_path = ""
        return TranscriptContext()


class SherpaRecognizerMixin:
    def _build_recognizer(self, model_dir_str: str, sample_rate_hz: int, num_threads: int, device: str):
        import sherpa_onnx  # type: ignore

        model_dir = Path(model_dir_str)
        encoder = next(model_dir.glob("encoder-*.onnx"), None)
        decoder = next(model_dir.glob("decoder-*.onnx"), None)
        joiner = next(model_dir.glob("joiner-*.onnx"), None)
        tokens = model_dir / "tokens.txt"
        if not encoder or not decoder or not joiner or not tokens.exists():
            return None
        provider = device if device in {"cpu", "cuda", "coreml"} else "cpu"
        return sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(tokens),
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            num_threads=num_threads,
            sample_rate=sample_rate_hz,
            feature_dim=80,
            decoding_method="greedy_search",
            provider=provider,
        )

    def _decode_waveform(self, recognizer, sample_rate_hz: int, waveform):
        stream = recognizer.create_stream()
        stream.accept_waveform(sample_rate_hz, waveform)
        stream.input_finished()
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        return recognizer.get_result(stream).strip()


class SherpaOnnxEngine(BaseTranscriptionEngine, SherpaRecognizerMixin):
    def __init__(self, config: MicrophoneConfig) -> None:
        super().__init__()
        self.config = config
        self.last_capture_at = 0.0
        self._recognizer = None
        self.artifacts = ArtifactStore(Path(config.archive_dir))

    def collect(self) -> TranscriptContext:
        self.last_artifact_path = ""
        if not self.config.enabled:
            return TranscriptContext()
        now = time.time()
        if now - self.last_capture_at < self.config.cooldown_seconds:
            return TranscriptContext()
        self.last_capture_at = now
        try:
            import numpy as np  # type: ignore
            import sounddevice as sd  # type: ignore
        except ImportError:
            return TranscriptContext(text="", source="missing_sherpa_onnx_dependencies")
        if self._recognizer is None:
            self._recognizer = self._build_recognizer(self.config.sherpa_model_dir, self.config.sample_rate_hz, self.config.sherpa_num_threads, self.config.device)
            if self._recognizer is None:
                return TranscriptContext(text="", source="missing_sherpa_model_files")
        frames = int(self.config.sample_rate_hz * self.config.phrase_seconds)
        audio = sd.rec(frames, samplerate=self.config.sample_rate_hz, channels=self.config.channels, dtype="float32", device=self.config.device_name or None)
        sd.wait()
        waveform = np.squeeze(audio)
        waveform = np.clip(waveform, -1.0, 1.0).astype("float32")
        if waveform.size == 0:
            return TranscriptContext()
        audio_path = self.artifacts.reserve_path("mic", ".wav")
        save_wav(audio_path, waveform, self.config.sample_rate_hz)
        self.last_artifact_path = str(audio_path)
        try:
            text = self._decode_waveform(self._recognizer, self.config.sample_rate_hz, waveform)
            return TranscriptContext(text=text, source="sherpa_onnx_mic")
        except Exception as exc:
            return TranscriptContext(text="", source=f"sherpa_onnx_error:{exc}")


class SystemAudioTranscriber(BaseTranscriptionEngine, SherpaRecognizerMixin):
    def __init__(self, config: SystemAudioConfig) -> None:
        super().__init__()
        self.config = config
        self.last_capture_at = 0.0
        self._recognizer = None
        self.artifacts = ArtifactStore(Path(config.archive_dir))

    def collect(self) -> TranscriptContext:
        self.last_artifact_path = ""
        if not self.config.enabled:
            return TranscriptContext()
        now = time.time()
        if now - self.last_capture_at < self.config.cooldown_seconds:
            return TranscriptContext()
        self.last_capture_at = now
        try:
            import numpy as np  # type: ignore
            import soundcard as sc  # type: ignore
        except ImportError:
            return TranscriptContext(text="", source="missing_system_audio_dependencies")
        if self._recognizer is None:
            self._recognizer = self._build_recognizer(self.config.sherpa_model_dir, self.config.sample_rate_hz, self.config.sherpa_num_threads, self.config.device)
            if self._recognizer is None:
                return TranscriptContext(text="", source="missing_sherpa_model_files")
        try:
            speaker = sc.default_speaker()
            if speaker is None:
                return TranscriptContext(text="", source="no_system_speaker")
            mic = sc.get_microphone(id=str(speaker.name), include_loopback=True)
            frames = int(self.config.sample_rate_hz * self.config.phrase_seconds)
            with mic.recorder(samplerate=self.config.sample_rate_hz) as recorder:
                data = recorder.record(numframes=frames)
            waveform = data[:, 0] if len(data.shape) > 1 else data
            waveform = np.clip(waveform, -1.0, 1.0).astype("float32")
            if waveform.size == 0:
                return TranscriptContext()
            audio_path = self.artifacts.reserve_path("system", ".wav")
            save_wav(audio_path, waveform, self.config.sample_rate_hz)
            self.last_artifact_path = str(audio_path)
            text = self._decode_waveform(self._recognizer, self.config.sample_rate_hz, waveform)
            return TranscriptContext(text=text, source="sherpa_onnx_system")
        except Exception as exc:
            return TranscriptContext(text="", source=f"system_audio_error:{exc}")


class FasterWhisperEngine(BaseTranscriptionEngine):
    def __init__(self, config: MicrophoneConfig, low_latency: bool) -> None:
        super().__init__()
        self.config = config
        self.low_latency = low_latency
        self.last_capture_at = 0.0
        self._model = None
        self.artifacts = ArtifactStore(Path(config.archive_dir))

    def collect(self) -> TranscriptContext:
        self.last_artifact_path = ""
        if not self.config.enabled:
            return TranscriptContext()
        now = time.time()
        if now - self.last_capture_at < self.config.cooldown_seconds:
            return TranscriptContext()
        self.last_capture_at = now
        try:
            import numpy as np  # type: ignore
            import sounddevice as sd  # type: ignore
            from faster_whisper import WhisperModel  # type: ignore
        except ImportError:
            suffix = "fast" if self.low_latency else "accurate"
            return TranscriptContext(text="", source=f"missing_{suffix}_stt_dependencies")
        if self._model is None:
            device = self.config.device if self.config.device != "auto" else "cpu"
            model_size = self.config.model_size if not self.low_latency else "base.en"
            beam_size = self.config.beam_size if not self.low_latency else 1
            self._model = WhisperModel(model_size, device=device, compute_type=self.config.compute_type)
            self._beam_size = beam_size
        frames = int(self.config.sample_rate_hz * self.config.phrase_seconds)
        audio = sd.rec(frames, samplerate=self.config.sample_rate_hz, channels=self.config.channels, dtype="float32", device=self.config.device_name or None)
        sd.wait()
        mono = np.squeeze(audio)
        mono = np.clip(mono, -1.0, 1.0)
        if mono.size == 0:
            return TranscriptContext()
        audio_path = self.artifacts.reserve_path("mic", ".wav")
        save_wav(audio_path, mono, self.config.sample_rate_hz)
        self.last_artifact_path = str(audio_path)
        try:
            segments, _ = self._model.transcribe(str(audio_path), language=self.config.language_code, beam_size=self._beam_size, vad_filter=self.config.vad_filter, condition_on_previous_text=False)
            text = " ".join(segment.text.strip() for segment in segments).strip()
            source = "fast_stt" if self.low_latency else "accurate_stt"
            return TranscriptContext(text=text, source=source)
        except Exception as exc:
            return TranscriptContext(text="", source=f"stt_error:{exc}")


class MicrophoneTranscriber:
    def __init__(self, config: MicrophoneConfig) -> None:
        self.engine = self._build_engine(config)

    def _build_engine(self, config: MicrophoneConfig) -> BaseTranscriptionEngine:
        if not config.enabled:
            return NullTranscriptionEngine()
        if config.provider == "accurate":
            return FasterWhisperEngine(config, low_latency=False)
        return SherpaOnnxEngine(config)

    def collect(self) -> TranscriptContext:
        return self.engine.collect()

    @property
    def last_artifact_path(self) -> str:
        return self.engine.last_artifact_path
