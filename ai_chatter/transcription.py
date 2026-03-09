from __future__ import annotations

import json
import re
import time
from collections import deque
from pathlib import Path
from urllib import parse, request, error

from ai_chatter.config import APP_DIR, MicrophoneConfig, SystemAudioConfig
from ai_chatter.env_tools import get_env_value
from ai_chatter.models import TranscriptContext
from ai_chatter.persistence import ArtifactStore
from ai_chatter.sensors import save_wav


FILLER_WORDS = {
    "ah", "aha", "ahh", "ahhh", "uh", "uhh", "uhhh", "um", "umm", "ummm", "oh", "ooh", "oooh",
    "hmm", "hmmm", "mm", "mmm", "er", "erm", "eh", "huh", "hm"
}


class BaseTranscriptionEngine:
    def __init__(self) -> None:
        self.last_artifact_path = ""

    def collect(self) -> TranscriptContext:
        raise NotImplementedError


class NullTranscriptionEngine(BaseTranscriptionEngine):
    def collect(self) -> TranscriptContext:
        self.last_artifact_path = ""
        return TranscriptContext()


class SpeechQualityMixin:
    def _audio_has_speech(self, waveform, min_rms_level: float, min_peak_level: float) -> bool:
        import numpy as np  # type: ignore

        if waveform is None or getattr(waveform, "size", 0) == 0:
            return False
        rms = float(np.sqrt(np.mean(np.square(waveform))))
        peak = float(np.max(np.abs(waveform)))
        return rms >= min_rms_level or peak >= min_peak_level

    def _clean_transcript(self, text: str, min_chars: int, suppress_fillers: bool) -> str:
        clean = " ".join((text or "").strip().split())
        if len(clean) < min_chars:
            return ""
        if not suppress_fillers:
            return clean
        lowered = re.sub(r"[^a-z\s]", "", clean.lower()).strip()
        if not lowered:
            return ""
        tokens = [token for token in lowered.split() if token]
        if not tokens:
            return ""
        if len(tokens) == 1 and tokens[0] in FILLER_WORDS:
            return ""
        if len(tokens) == 2 and all(token in FILLER_WORDS for token in tokens):
            return ""
        return clean

    def _record_microphone_turn(self, config: MicrophoneConfig):
        import math
        import numpy as np  # type: ignore
        import sounddevice as sd  # type: ignore

        chunk_frames = max(1, int(config.sample_rate_hz * (config.chunk_ms / 1000.0)))
        start_needed = max(1, math.ceil(config.start_speech_seconds * 1000 / config.chunk_ms))
        end_needed = max(1, math.ceil(config.end_silence_seconds * 1000 / config.chunk_ms))
        pre_roll_chunks = max(1, math.ceil(config.pre_roll_seconds * 1000 / config.chunk_ms))
        max_chunks = max(start_needed + end_needed + pre_roll_chunks + 1, int(config.max_turn_seconds * 1000 / config.chunk_ms))
        timeout_chunks = max(1, int(config.listen_timeout_seconds * 1000 / config.chunk_ms))

        heard_speech = False
        speech_chunks = 0
        silence_chunks = 0
        collected = []
        pre_roll = deque(maxlen=pre_roll_chunks)

        with sd.InputStream(samplerate=config.sample_rate_hz, channels=config.channels, dtype="float32", device=config.device_name or None, blocksize=chunk_frames) as stream:
            for _ in range(timeout_chunks):
                chunk, _ = stream.read(chunk_frames)
                mono = np.squeeze(chunk)
                mono = np.clip(mono, -1.0, 1.0).astype("float32")
                pre_roll.append(mono)
                is_speech = self._audio_has_speech(mono, config.min_rms_level, config.min_peak_level)
                if not heard_speech:
                    if is_speech:
                        speech_chunks += 1
                        if speech_chunks >= start_needed:
                            heard_speech = True
                            collected.extend(list(pre_roll))
                            silence_chunks = 0
                    else:
                        speech_chunks = 0
                    continue

                collected.append(mono)
                if is_speech:
                    silence_chunks = 0
                else:
                    silence_chunks += 1
                    if silence_chunks >= end_needed:
                        break
                if len(collected) >= max_chunks:
                    break

        if not heard_speech or not collected:
            return None
        waveform = np.concatenate(collected).astype("float32")
        if waveform.size == 0:
            return None
        return waveform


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


class DeepgramMixin:
    def __init__(self) -> None:
        self.dotenv_path = APP_DIR / ".env"

    def _deepgram_transcribe(self, audio_path: Path, api_key_env: str, model: str, language_code: str, smart_format: bool) -> TranscriptContext:
        api_key = get_env_value(api_key_env, self.dotenv_path)
        if not api_key:
            return TranscriptContext(text="", source=f"missing_{api_key_env}")
        params = {"model": model, "smart_format": "true" if smart_format else "false", "punctuate": "true"}
        if language_code:
            params["language"] = language_code
        url = f"https://api.deepgram.com/v1/listen?{parse.urlencode(params)}"
        req = request.Request(url, data=audio_path.read_bytes(), headers={"Authorization": f"Token {api_key}", "Content-Type": "audio/wav"}, method="POST")
        try:
            with request.urlopen(req, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except error.URLError as exc:
            return TranscriptContext(text="", source=f"deepgram_error:{exc}")
        try:
            transcript = payload["results"]["channels"][0]["alternatives"][0]["transcript"].strip()
        except (KeyError, IndexError, TypeError):
            transcript = ""
        return TranscriptContext(text=transcript, source=f"deepgram:{model}")


class SherpaOnnxEngine(BaseTranscriptionEngine, SherpaRecognizerMixin, SpeechQualityMixin):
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
            return TranscriptContext(source="cooldown")
        self.last_capture_at = now
        try:
            waveform = self._record_microphone_turn(self.config)
        except ImportError:
            return TranscriptContext(text="", source="missing_sherpa_onnx_dependencies")
        except Exception as exc:
            return TranscriptContext(text="", source=f"mic_capture_error:{exc}")
        if waveform is None:
            return TranscriptContext(source="no_speech_detected")
        if self._recognizer is None:
            self._recognizer = self._build_recognizer(self.config.sherpa_model_dir, self.config.sample_rate_hz, self.config.sherpa_num_threads, self.config.device)
            if self._recognizer is None:
                return TranscriptContext(text="", source="missing_sherpa_model_files")
        audio_path = self.artifacts.reserve_path("mic", ".wav")
        save_wav(audio_path, waveform, self.config.sample_rate_hz)
        self.last_artifact_path = str(audio_path)
        try:
            text = self._decode_waveform(self._recognizer, self.config.sample_rate_hz, waveform)
            text = self._clean_transcript(text, self.config.min_transcript_chars, self.config.suppress_fillers)
            return TranscriptContext(text=text, source="sherpa_onnx_mic" if text else "suppressed_filler")
        except Exception as exc:
            return TranscriptContext(text="", source=f"sherpa_onnx_error:{exc}")


class DeepgramMicrophoneEngine(BaseTranscriptionEngine, DeepgramMixin, SpeechQualityMixin):
    def __init__(self, config: MicrophoneConfig) -> None:
        BaseTranscriptionEngine.__init__(self)
        DeepgramMixin.__init__(self)
        self.config = config
        self.last_capture_at = 0.0
        self.artifacts = ArtifactStore(Path(config.archive_dir))

    def collect(self) -> TranscriptContext:
        self.last_artifact_path = ""
        if not self.config.enabled:
            return TranscriptContext()
        now = time.time()
        if now - self.last_capture_at < self.config.cooldown_seconds:
            return TranscriptContext(source="cooldown")
        self.last_capture_at = now
        try:
            waveform = self._record_microphone_turn(self.config)
        except ImportError:
            return TranscriptContext(text="", source="missing_deepgram_dependencies")
        except Exception as exc:
            return TranscriptContext(text="", source=f"mic_capture_error:{exc}")
        if waveform is None:
            return TranscriptContext(source="no_speech_detected")
        audio_path = self.artifacts.reserve_path("mic", ".wav")
        save_wav(audio_path, waveform, self.config.sample_rate_hz)
        self.last_artifact_path = str(audio_path)
        transcript = self._deepgram_transcribe(audio_path, self.config.deepgram_api_key_env, self.config.deepgram_model, self.config.language_code, self.config.deepgram_smart_format)
        clean = self._clean_transcript(transcript.text, self.config.min_transcript_chars, self.config.suppress_fillers)
        return TranscriptContext(text=clean, source=transcript.source if clean else "suppressed_filler")


class FasterWhisperChunkMixin(SpeechQualityMixin):
    def _whisper_transcribe_path(self, audio_path: Path, model_size: str, device: str, compute_type: str, language_code: str, beam_size: int, vad_filter: bool, cache: dict) -> TranscriptContext:
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except ImportError:
            return TranscriptContext(text="", source="missing_accurate_stt_dependencies")
        cache_key = f"{model_size}|{device}|{compute_type}|{beam_size}"
        if cache.get("key") != cache_key:
            cache["model"] = WhisperModel(model_size, device=device, compute_type=compute_type)
            cache["key"] = cache_key
        segments, _ = cache["model"].transcribe(str(audio_path), language=language_code, beam_size=beam_size, vad_filter=vad_filter, condition_on_previous_text=False)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        return TranscriptContext(text=text, source="accurate_stt")


class SystemAudioTranscriber(BaseTranscriptionEngine, SherpaRecognizerMixin, DeepgramMixin, FasterWhisperChunkMixin):
    def __init__(self, config: SystemAudioConfig) -> None:
        BaseTranscriptionEngine.__init__(self)
        DeepgramMixin.__init__(self)
        self.config = config
        self.last_capture_at = 0.0
        self._recognizer = None
        self._whisper_cache: dict = {}
        self.artifacts = ArtifactStore(Path(config.archive_dir))

    def collect(self) -> TranscriptContext:
        self.last_artifact_path = ""
        if not self.config.enabled:
            return TranscriptContext()
        now = time.time()
        if now - self.last_capture_at < self.config.cooldown_seconds:
            return TranscriptContext(source="cooldown")
        self.last_capture_at = now
        try:
            import numpy as np  # type: ignore
            import soundcard as sc  # type: ignore
        except ImportError:
            return TranscriptContext(text="", source="missing_system_audio_dependencies")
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
            if getattr(waveform, "size", 0) == 0:
                return TranscriptContext(source="empty_capture")
            audio_path = self.artifacts.reserve_path("system", ".wav")
            save_wav(audio_path, waveform, self.config.sample_rate_hz)
            self.last_artifact_path = str(audio_path)
            if self.config.provider == "deepgram":
                return self._deepgram_transcribe(audio_path, self.config.deepgram_api_key_env, self.config.deepgram_model, self.config.language_code, self.config.deepgram_smart_format)
            if self.config.provider == "accurate":
                device = self.config.device if self.config.device != "auto" else "cpu"
                return self._whisper_transcribe_path(audio_path, self.config.model_size, device, self.config.compute_type, self.config.language_code, self.config.beam_size, self.config.vad_filter, self._whisper_cache)
            if self._recognizer is None:
                self._recognizer = self._build_recognizer(self.config.sherpa_model_dir, self.config.sample_rate_hz, self.config.sherpa_num_threads, self.config.device)
                if self._recognizer is None:
                    return TranscriptContext(text="", source="missing_sherpa_model_files")
            text = self._decode_waveform(self._recognizer, self.config.sample_rate_hz, waveform)
            return TranscriptContext(text=text, source="sherpa_onnx_system")
        except Exception as exc:
            return TranscriptContext(text="", source=f"system_audio_error:{exc}")


class FasterWhisperEngine(BaseTranscriptionEngine, SpeechQualityMixin):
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
            return TranscriptContext(source="cooldown")
        self.last_capture_at = now
        try:
            waveform = self._record_microphone_turn(self.config)
        except ImportError:
            return TranscriptContext(text="", source="missing_accurate_stt_dependencies")
        except Exception as exc:
            return TranscriptContext(text="", source=f"mic_capture_error:{exc}")
        if waveform is None:
            return TranscriptContext(source="no_speech_detected")
        try:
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
        audio_path = self.artifacts.reserve_path("mic", ".wav")
        save_wav(audio_path, waveform, self.config.sample_rate_hz)
        self.last_artifact_path = str(audio_path)
        try:
            segments, _ = self._model.transcribe(str(audio_path), language=self.config.language_code, beam_size=self._beam_size, vad_filter=self.config.vad_filter, condition_on_previous_text=False)
            text = " ".join(segment.text.strip() for segment in segments).strip()
            text = self._clean_transcript(text, self.config.min_transcript_chars, self.config.suppress_fillers)
            source = "fast_stt" if self.low_latency else "accurate_stt"
            return TranscriptContext(text=text, source=source if text else "suppressed_filler")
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
        if config.provider == "deepgram":
            return DeepgramMicrophoneEngine(config)
        return SherpaOnnxEngine(config)

    def collect(self) -> TranscriptContext:
        return self.engine.collect()

    @property
    def last_artifact_path(self) -> str:
        return self.engine.last_artifact_path
