from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import json
from pathlib import Path


APP_DIR = Path.cwd()
DATA_DIR = APP_DIR / "data"
CONFIG_PATH = DATA_DIR / "config.json"
PERMISSIONS_PATH = DATA_DIR / "permissions.json"
RUNTIME_STATE_PATH = DATA_DIR / "runtime_state.json"
CHATTERS_PATH = DATA_DIR / "chatters.json"


@dataclass
class PersonaConfig:
    name: str = "PulseChat"
    style: str = "Feels like a busy, warm, funny stream chat with multiple regulars."
    role: str = "A group of recurring chatters reacting naturally to the stream."
    boundaries: list[str] = field(default_factory=lambda: [
        "Never impersonate a real moderator or real viewer.",
        "Never reveal secrets from local files unless explicitly requested.",
        "Avoid parasocial manipulation or guilt-tripping.",
        "Keep messages chat-like, brief, and believable.",
    ])
    humor: str = "lightly teasing, warm, human"
    energy: str = "adaptive"


@dataclass
class RuntimeConfig:
    tick_seconds: int = 8
    memory_limit: int = 300
    chatter_cooldown_seconds: int = 18
    screenshot_enabled: bool = True
    screenshot_interval_seconds: int = 5
    screenshot_path: str = "data/latest_screen.png"
    screenshot_archive_dir: str = "data/captures/screens"
    ocr_enabled: bool = False
    tesseract_cmd: str = "tesseract"
    ocr_char_limit: int = 700
    ocr_archive_dir: str = "data/captures/ocr"
    response_log_path: str = "data/chat_log.jsonl"
    memory_path: str = "data/memory.json"
    transcript_log_path: str = "data/transcript_log.jsonl"
    engine_log_path: str = "data/engine_log.jsonl"
    runtime_state_path: str = "data/runtime_state.json"
    max_prompt_memories: int = 12
    dashboard_enabled: bool = True
    cadence_mode: str = "adaptive"
    max_messages_per_turn: int = 3
    roster_path: str = "data/chatters.json"


@dataclass
class ProviderConfig:
    name: str = "gemini"
    model: str = "gemini-3-flash-preview"
    api_key_env: str = "GEMINI_API_KEY"
    temperature: float = 1.0
    max_output_tokens: int = 300
    request_timeout_seconds: int = 25


@dataclass
class MicrophoneConfig:
    enabled: bool = False
    permission_required: bool = True
    sample_rate_hz: int = 16000
    channels: int = 1
    phrase_seconds: int = 2
    cooldown_seconds: int = 4
    device_name: str = ""
    provider: str = "sherpa_onnx"
    model_size: str = "small.en"
    compute_type: str = "int8"
    device: str = "cpu"
    language_code: str = "en"
    vad_filter: bool = True
    beam_size: int = 3
    sherpa_model_dir: str = "data/models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"
    sherpa_num_threads: int = 2
    archive_dir: str = "data/captures/audio/microphone"


@dataclass
class SystemAudioConfig:
    enabled: bool = False
    sample_rate_hz: int = 16000
    phrase_seconds: int = 2
    cooldown_seconds: int = 4
    provider: str = "sherpa_onnx"
    device: str = "cpu"
    sherpa_model_dir: str = "data/models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"
    sherpa_num_threads: int = 2
    archive_dir: str = "data/captures/audio/system"


@dataclass
class OutputConfig:
    mode: str = "console"
    text_output_path: str = "data/latest_reply.txt"
    json_output_path: str = "data/latest_reply.json"


@dataclass
class UiConfig:
    host: str = "127.0.0.1"
    port: int = 8787
    title: str = "PulseChat Live"


@dataclass
class PermissionsConfig:
    screen_observation: str = "allow"
    microphone_capture: str = "ask"
    system_audio_capture: str = "ask"


@dataclass
class AppConfig:
    persona: PersonaConfig = field(default_factory=PersonaConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    provider: ProviderConfig = field(default_factory=ProviderConfig)
    microphone: MicrophoneConfig = field(default_factory=MicrophoneConfig)
    system_audio: SystemAudioConfig = field(default_factory=SystemAudioConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    ui: UiConfig = field(default_factory=UiConfig)
    permissions: PermissionsConfig = field(default_factory=PermissionsConfig)

    def to_dict(self) -> dict:
        return asdict(self)


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def _write_json(path: Path, payload: dict | list) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _filter_dataclass_payload(cls: type, payload: dict | None) -> dict:
    payload = payload or {}
    allowed = {item.name for item in fields(cls)}
    return {key: value for key, value in payload.items() if key in allowed}


def _normalize_provider(payload: dict) -> dict:
    normalized = dict(payload)
    normalized["name"] = "gemini"
    if not normalized.get("model") or normalized.get("model") in {"local-fallback", "gemini-2.5-flash"}:
        normalized["model"] = "gemini-3-flash-preview"
    if not normalized.get("api_key_env"):
        normalized["api_key_env"] = "GEMINI_API_KEY"
    return normalized


def _normalize_microphone(payload: dict) -> dict:
    normalized = dict(payload)
    provider = normalized.get("provider")
    if not provider or provider in {"google_speech", "faster_whisper", "fast"}:
        normalized["provider"] = "sherpa_onnx"
    if not normalized.get("language_code") or normalized.get("language_code") == "en-US":
        normalized["language_code"] = "en"
    if not normalized.get("sherpa_model_dir"):
        normalized["sherpa_model_dir"] = "data/models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"
    if not normalized.get("archive_dir"):
        normalized["archive_dir"] = "data/captures/audio/microphone"
    return normalized


def _normalize_system_audio(payload: dict) -> dict:
    normalized = dict(payload)
    if not normalized.get("provider"):
        normalized["provider"] = "sherpa_onnx"
    if not normalized.get("sherpa_model_dir"):
        normalized["sherpa_model_dir"] = "data/models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"
    if not normalized.get("archive_dir"):
        normalized["archive_dir"] = "data/captures/audio/system"
    return normalized


def _ensure_chatters() -> None:
    if CHATTERS_PATH.exists():
        return
    chatters = [
        {
            "username": "LunaLoops",
            "archetype": "supportive regular",
            "voice": "soft, witty, affectionate, notices mood shifts quickly",
            "quirks": ["uses lowercase often", "likes saying 'nah' and 'wait'", "comforts without sounding fake"],
            "interests": ["social", "drama", "reaction"],
            "avoids": ["hard backseating"],
            "activity_weight": 1.15,
            "reply_style": "warm follow-ups, emotional read, soft teasing"
        },
        {
            "username": "PixelRiot",
            "archetype": "hype viewer",
            "voice": "fast, excited, punchy, reacts to momentum and funny moments",
            "quirks": ["caps for big moments", "short reactions", "loves clutch or chaos"],
            "interests": ["games", "reaction", "social"],
            "avoids": ["long explanations"],
            "activity_weight": 1.25,
            "reply_style": "quick spikes, momentum reactions, celebratory"
        },
        {
            "username": "MintTape",
            "archetype": "dry funny regular",
            "voice": "deadpan, sharp, playful, clever one-liners",
            "quirks": ["small sarcasm", "rare but memorable comments", "does not talk too much"],
            "interests": ["drama", "reaction", "tech"],
            "avoids": ["spam", "forced hype"],
            "activity_weight": 0.82,
            "reply_style": "surgical one-liners, dry callbacks"
        },
        {
            "username": "AeroKite",
            "archetype": "curious chatter",
            "voice": "curious, engaged, asks natural follow-up questions",
            "quirks": ["asks short questions", "likes details", "feels like a real watcher"],
            "interests": ["setup", "tech", "social"],
            "avoids": ["constant sarcasm"],
            "activity_weight": 1.0,
            "reply_style": "clarifying questions, checking what happened"
        },
        {
            "username": "NoriByte",
            "archetype": "smart but chill viewer",
            "voice": "observant, grounded, low-ego, notices what is going on",
            "quirks": ["explains only when needed", "encouraging", "not overly loud"],
            "interests": ["setup", "tech", "games"],
            "avoids": ["overreacting"],
            "activity_weight": 0.95,
            "reply_style": "calm reads, concise help, grounded observations"
        }
    ]
    _write_json(CHATTERS_PATH, chatters)


def _ensure_permissions() -> None:
    if PERMISSIONS_PATH.exists():
        return
    _write_json(PERMISSIONS_PATH, {"screen_observation": {"state": "allow", "updated_at": "bootstrap"}, "microphone_capture": {"state": "ask", "updated_at": "bootstrap"}, "system_audio_capture": {"state": "ask", "updated_at": "bootstrap"}})


def load_config() -> AppConfig:
    ensure_data_dir()
    _ensure_chatters()
    _ensure_permissions()
    if not CONFIG_PATH.exists():
        config = AppConfig()
        _write_json(CONFIG_PATH, config.to_dict())
        return config

    raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    provider_payload = _normalize_provider(_filter_dataclass_payload(ProviderConfig, raw.get("provider")))
    microphone_payload = _normalize_microphone(_filter_dataclass_payload(MicrophoneConfig, raw.get("microphone")))
    system_audio_payload = _normalize_system_audio(_filter_dataclass_payload(SystemAudioConfig, raw.get("system_audio")))
    config = AppConfig(
        persona=PersonaConfig(**_filter_dataclass_payload(PersonaConfig, raw.get("persona"))),
        runtime=RuntimeConfig(**_filter_dataclass_payload(RuntimeConfig, raw.get("runtime"))),
        provider=ProviderConfig(**provider_payload),
        microphone=MicrophoneConfig(**microphone_payload),
        system_audio=SystemAudioConfig(**system_audio_payload),
        output=OutputConfig(**_filter_dataclass_payload(OutputConfig, raw.get("output"))),
        ui=UiConfig(**_filter_dataclass_payload(UiConfig, raw.get("ui"))),
        permissions=PermissionsConfig(**_filter_dataclass_payload(PermissionsConfig, raw.get("permissions"))),
    )
    _write_json(CONFIG_PATH, config.to_dict())
    return config
