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
GENERATED_CHATTERS_PATH = DATA_DIR / "generated_chatters.json"


@dataclass
class PersonaConfig:
    name: str = "PulseChat"
    style: str = "Feels like a busy, warm, funny stream chat with multiple regulars."
    role: str = "A group of recurring chatters reacting naturally to the stream."
    boundaries: list[str] = field(default_factory=lambda: [
        "Never impersonate a real moderator or real viewer.",
        "Never use proper grammar or punctuation unless being intentionally sarcastic.",
        "Talk like a Twitch chatter: use slang (W, L, bro, rip, chat, real, based, wild).",
        "React in short bursts (1-5 words). Never write complete sentences or paragraphs.",
        "Tease the streamer when they mess up, hype them when they clutch.",
        "Occassionally reply to other chatters instead of the streamer.",
        "Never act like an AI assistant. You are a human degenerate watching a stream.",
    ])
    humor: str = "sarcastic, brain-rotted, inside jokes, light roasting"
    energy: str = "chaotic but grounded"


@dataclass
class RuntimeConfig:
    tick_seconds: int = 8
    focus_interval_seconds: float = 0.5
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
    camera_enabled: bool = True
    camera_path: str = "data/latest_camera.jpg"
    camera_archive_dir: str = "data/captures/camera"
    camera_interval_seconds: int = 5
    response_log_path: str = "data/chat_log.jsonl"
    memory_path: str = "data/memory.json"
    transcript_log_path: str = "data/transcript_log.jsonl"
    engine_log_path: str = "data/engine_log.jsonl"
    runtime_state_path: str = "data/runtime_state.json"
    max_prompt_memories: int = 12
    dashboard_enabled: bool = True
    cadence_mode: str = "adaptive"
    active_chatter_count: int = 3
    max_messages_per_turn: int = 3
    max_parallel_generations: int = 3
    roster_path: str = "data/chatters.json"
    generated_roster_path: str = "data/generated_chatters.json"


@dataclass
class ProviderConfig:
    name: str = "gemini"
    model: str = "gemini-3.1-flash-lite-preview"
    api_key_env: str = "GEMINI_API_KEY"
    temperature: float = 0.7
    max_output_tokens: int = 700
    request_timeout_seconds: int = 25
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_keep_alive: str = "10m"
    ollama_num_ctx: int = 4096
    # Qwen3.5 recommended sampling — instruct mode for general tasks
    ollama_top_p: float = 0.8
    ollama_top_k: int = 20
    ollama_min_p: float = 0.0
    ollama_presence_penalty: float = 1.5
    ollama_repeat_penalty: float = 1.0
    ollama_think: bool = False  # False = instruct/non-thinking mode


@dataclass
class MicrophoneConfig:
    enabled: bool = False
    permission_required: bool = True
    sample_rate_hz: int = 16000
    channels: int = 1
    phrase_seconds: int = 3
    cooldown_seconds: float = 1.0
    device_name: str = ""
    provider: str = "deepgram"
    model_size: str = "small.en"
    compute_type: str = "int8"
    device: str = "cpu"
    language_code: str = "en"
    vad_filter: bool = True
    beam_size: int = 3
    sherpa_model_dir: str = "data/models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"
    sherpa_num_threads: int = 2
    archive_dir: str = "data/captures/audio/microphone"
    deepgram_api_key_env: str = "DEEPGRAM_API_KEY"
    deepgram_model: str = "nova-2"
    deepgram_smart_format: bool = True
    min_rms_level: float = 0.002
    min_peak_level: float = 0.01
    min_transcript_chars: int = 2
    suppress_fillers: bool = False
    start_speech_seconds: float = 0.18
    end_silence_seconds: float = 1.5
    max_turn_seconds: float = 25.0
    listen_timeout_seconds: float = 25.0
    chunk_ms: int = 120
    pre_roll_seconds: float = 0.45


@dataclass
class SystemAudioConfig:
    enabled: bool = True
    sample_rate_hz: int = 16000
    phrase_seconds: int = 3
    cooldown_seconds: float = 0.0
    provider: str = "accurate"
    device: str = "cpu"
    model_size: str = "base.en"
    compute_type: str = "int8"
    language_code: str = "en"
    vad_filter: bool = True
    beam_size: int = 2
    sherpa_model_dir: str = "data/models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"
    sherpa_num_threads: int = 2
    archive_dir: str = "data/captures/audio/system"
    deepgram_api_key_env: str = "DEEPGRAM_API_KEY"
    deepgram_model: str = "nova-2"
    deepgram_smart_format: bool = True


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


def _normalize_persona(payload: dict) -> dict:
    normalized = dict(payload)
    if not normalized.get("boundaries"):
        normalized["boundaries"] = PersonaConfig().boundaries
    return normalized


def _normalize_provider(payload: dict) -> dict:
    normalized = dict(payload)
    provider_name = str(normalized.get("name") or "gemini").strip().lower()
    model = str(normalized.get("model") or "").strip()
    # Auto-detect Ollama: models with ':' that aren't Gemini are Ollama models
    if provider_name != "ollama" and ":" in model and not model.startswith("gemini"):
        provider_name = "ollama"
    normalized["name"] = provider_name
    normalized.setdefault("ollama_base_url", "http://127.0.0.1:11434")
    normalized.setdefault("ollama_keep_alive", "10m")
    normalized.setdefault("ollama_num_ctx", 4096)
    if provider_name == "ollama":
        if not model or model in {"local-fallback", "gemini-2.5-flash", "gemini-3-flash-preview"}:
            normalized["model"] = "qwen3.5:4b"
        normalized.setdefault("api_key_env", "GEMINI_API_KEY")
        # Ollama local needs higher timeout (model loading + inference)
        if int(normalized.get("request_timeout_seconds", 25)) < 120:
            normalized["request_timeout_seconds"] = 120
        # Qwen3.5 recommended sampling — instruct mode for general tasks
        normalized.setdefault("temperature", 0.7)
        normalized.setdefault("ollama_top_p", 0.8)
        normalized.setdefault("ollama_top_k", 20)
        normalized.setdefault("ollama_min_p", 0.0)
        normalized.setdefault("ollama_presence_penalty", 1.5)
        normalized.setdefault("ollama_repeat_penalty", 1.0)
        normalized.setdefault("ollama_think", False)
        return normalized
    normalized["name"] = "gemini"
    if not model or model in {"local-fallback", "gemini-2.5-flash", "gemini-3-flash-preview"}:
        normalized["model"] = "gemini-3.1-flash-lite-preview"
    if not normalized.get("api_key_env"):
        normalized["api_key_env"] = "GEMINI_API_KEY"
    return normalized


def _normalize_microphone(payload: dict) -> dict:
    normalized = dict(payload)
    if not normalized.get("provider"):
        normalized["provider"] = "deepgram"
    if not normalized.get("language_code") or normalized.get("language_code") == "en-US":
        normalized["language_code"] = "en"
    if not normalized.get("sherpa_model_dir"):
        normalized["sherpa_model_dir"] = "data/models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17"
    if not normalized.get("archive_dir"):
        normalized["archive_dir"] = "data/captures/audio/microphone"
    if int(normalized.get("phrase_seconds", 3)) > 4:
        normalized["phrase_seconds"] = 3
    if float(normalized.get("cooldown_seconds", 1.0)) > 3.0:
        normalized["cooldown_seconds"] = 1.0
    if not normalized.get("deepgram_api_key_env"):
        normalized["deepgram_api_key_env"] = "DEEPGRAM_API_KEY"
    if not normalized.get("deepgram_model"):
        normalized["deepgram_model"] = "nova-2"
    if float(normalized.get("min_rms_level", 0.002)) > 0.002:
        normalized["min_rms_level"] = 0.002
    if float(normalized.get("min_peak_level", 0.01)) > 0.01:
        normalized["min_peak_level"] = 0.01
    if int(normalized.get("min_transcript_chars", 2)) > 2:
        normalized["min_transcript_chars"] = 2
    normalized["suppress_fillers"] = False
    normalized.setdefault("start_speech_seconds", 0.18)
    normalized.setdefault("end_silence_seconds", 0.75)
    normalized.setdefault("max_turn_seconds", 12.0)
    normalized.setdefault("listen_timeout_seconds", 15.0)
    normalized.setdefault("chunk_ms", 120)
    normalized.setdefault("pre_roll_seconds", 0.45)
    return normalized


def _normalize_runtime(payload: dict, is_local: bool = False) -> dict:
    normalized = dict(payload)
    active_count = int(normalized.get("active_chatter_count", normalized.get("max_messages_per_turn", 3)) or 3)
    active_count = max(1, min(64, active_count))
    normalized["active_chatter_count"] = active_count
    normalized["max_messages_per_turn"] = active_count
    max_parallel = active_count
    if is_local:
        # Local inference (Ollama) can only run ~1-2 jobs concurrently on a single GPU
        max_parallel = min(2, active_count)
    normalized["max_parallel_generations"] = max_parallel
    normalized.setdefault("generated_roster_path", "data/generated_chatters.json")
    return normalized


def _normalize_system_audio(payload: dict) -> dict:
    normalized = dict(payload)
    normalized.setdefault("provider", "accurate")
    normalized.setdefault("archive_dir", "data/captures/audio/system")
    normalized.setdefault("model_size", "base.en")
    normalized.setdefault("compute_type", "int8")
    normalized.setdefault("language_code", "en")
    normalized.setdefault("vad_filter", True)
    normalized.setdefault("beam_size", 2)
    normalized.setdefault("sherpa_model_dir", "data/models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17")
    normalized.setdefault("deepgram_api_key_env", "DEEPGRAM_API_KEY")
    normalized.setdefault("deepgram_model", "nova-2")
    normalized["cooldown_seconds"] = 0.0
    return normalized


def _ensure_chatters() -> None:
    if CHATTERS_PATH.exists():
        return
    chatters = [
        {
            "username": "LunaLoops",
            "archetype": "the lurker who only speaks to correct someone",
            "voice": "deadpan, lowercase, slightly annoyed",
            "quirks": ["corrects the streamer", "uses 'erm'", "short one word replies like 'no' or 'fake'"],
            "interests": ["tech", "setup", "drama"],
            "avoids": ["hype", "emotes", "punctuation"],
            "activity_weight": 0.5,
            "reply_style": "corrections, 'actually', sighing"
        },
        {
            "username": "PixelRiot",
            "archetype": "brain-rotted hype beast",
            "voice": "loud, slang-heavy, overreacts to everything",
            "quirks": ["spamming W or L", "calling things 'chat is this real'", "saying 'bro'"],
            "interests": ["games", "reaction", "drama"],
            "avoids": ["sentences longer than 4 words", "helping"],
            "activity_weight": 1.4,
            "reply_style": "W, L, rip, wild, nahhh"
        },
        {
            "username": "MintTape",
            "archetype": "the dry sarcastic regular",
            "voice": "sarcastic, unimpressed, roasting the streamer",
            "quirks": ["calls the streamer by name just to roast them", "says 'my streamer'", "predicts failures"],
            "interests": ["drama", "games", "social"],
            "avoids": ["being nice", "using caps"],
            "activity_weight": 1.0,
            "reply_style": "roasts, 'classic', doubt"
        },
        {
            "username": "AeroKite",
            "archetype": "the innocent confused viewer",
            "voice": "confused, always out of the loop, asking questions",
            "quirks": ["asking 'what game is this'", "saying 'wait what happened'", "typing '?'"],
            "interests": ["social", "games", "reaction"],
            "avoids": ["knowing what's going on", "toxic slang"],
            "activity_weight": 0.8,
            "reply_style": "?, wait, what, who"
        },
        {
            "username": "NoriByte",
            "archetype": "the backseating know-it-all",
            "voice": "bossy, frustrated, knows better than the streamer",
            "quirks": ["telling streamer exactly what to do", "saying 'literally just'", "facepalming"],
            "interests": ["tech", "setup", "games"],
            "avoids": ["praising", "being chill"],
            "activity_weight": 1.1,
            "reply_style": "backseating, commands, 'bro just click it'"
        }
    ]
    _write_json(CHATTERS_PATH, chatters)


def _ensure_permissions() -> None:
    if PERMISSIONS_PATH.exists():
        return
    _write_json(PERMISSIONS_PATH, {
        "screen_observation": {"state": "allow", "updated_at": "bootstrap"},
        "microphone_capture": {"state": "ask", "updated_at": "bootstrap"},
        "system_audio_capture": {"state": "ask", "updated_at": "bootstrap"},
    })


def load_config() -> AppConfig:
    ensure_data_dir()
    _ensure_chatters()
    _ensure_permissions()
    if not CONFIG_PATH.exists():
        config = AppConfig()
        _write_json(CONFIG_PATH, config.to_dict())
        return config

    try:
        raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8") or "{}")
    except json.JSONDecodeError:
        raw = {}
    provider_payload = _normalize_provider(_filter_dataclass_payload(ProviderConfig, raw.get("provider")))
    is_local = provider_payload.get("name") == "ollama"
    config = AppConfig(
        persona=PersonaConfig(**_normalize_persona(_filter_dataclass_payload(PersonaConfig, raw.get("persona")))),
        runtime=RuntimeConfig(**_normalize_runtime(_filter_dataclass_payload(RuntimeConfig, raw.get("runtime")), is_local=is_local)),
        provider=ProviderConfig(**provider_payload),
        microphone=MicrophoneConfig(**_normalize_microphone(_filter_dataclass_payload(MicrophoneConfig, raw.get("microphone")))),
        system_audio=SystemAudioConfig(**_normalize_system_audio(_filter_dataclass_payload(SystemAudioConfig, raw.get("system_audio")))),
        output=OutputConfig(**_filter_dataclass_payload(OutputConfig, raw.get("output"))),
        ui=UiConfig(**_filter_dataclass_payload(UiConfig, raw.get("ui"))),
        permissions=PermissionsConfig(**_filter_dataclass_payload(PermissionsConfig, raw.get("permissions"))),
    )
    _write_json(CONFIG_PATH, config.to_dict())
    return config
