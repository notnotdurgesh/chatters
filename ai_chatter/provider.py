from __future__ import annotations

import base64
import io
import json
import re
import shutil
import tempfile
from pathlib import Path
from urllib import error, request

from ai_chatter.config import APP_DIR, AppConfig
from ai_chatter.env_tools import get_env_value
from ai_chatter.models import ChatterMessage, Observation
from ai_chatter.persistence import MemoryStore
from ai_chatter.personality import PersonalityEngine


class GeminiClient:
    def __init__(self, config: AppConfig, personality: PersonalityEngine) -> None:
        self.config = config
        self.personality = personality
        self.dotenv_path = APP_DIR / ".env"

    def _is_ollama(self) -> bool:
        """Detect Ollama provider — check name AND model format (Ollama uses 'model:tag')."""
        if self.config.provider.name == "ollama":
            return True
        model = self.config.provider.model or ""
        if ":" in model and not model.startswith("gemini"):
            return True
        return False

    def generate_chatters(self, observation: Observation, memory: MemoryStore, followup_targets: list[str], requested_usernames: list[str] | None = None) -> tuple[list[ChatterMessage], str]:
        requested_usernames = requested_usernames or []
        if self._is_ollama():
            return self._generate_ollama(observation, memory, followup_targets, requested_usernames)
        return self._generate_gemini(observation, memory, followup_targets, requested_usernames)

    def _generate_gemini(self, observation: Observation, memory: MemoryStore, followup_targets: list[str], requested_usernames: list[str]) -> tuple[list[ChatterMessage], str]:
        api_key = get_env_value(self.config.provider.api_key_env, self.dotenv_path)
        if not api_key:
            return [], (f"Missing {self.config.provider.api_key_env}. Set it in the current shell, Windows user env, or {self.dotenv_path.name}.")
        prompt = self._build_prompt(observation, memory, followup_targets, requested_usernames)

        contents = [prompt]
        image_hints = []
        for name, image_path in [("Camera", observation.camera.image_path), ("Screen", observation.screen.screenshot_path)]:
            img = self._load_pil_image(image_path)
            if img is not None:
                contents.append(img)
                image_hints.append(name)
        
        if image_hints:
            hint_str = "Attached images: " + ", ".join(f"Image {i+1} is the {n}" for i, n in enumerate(image_hints)) + "."
            contents[0] += f"\n\n<MULTIMODAL_ATTACHMENTS>\n{hint_str}\n</MULTIMODAL_ATTACHMENTS>"

        try:
            from google import genai  # type: ignore
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(model=self.config.provider.model, contents=contents)
            text = getattr(response, "text", "") or ""
            return self._parse_messages(text), "gemini_sdk"
        except ImportError:
            return self._generate_gemini_rest(prompt, api_key)
        except Exception as exc:
            return [], f"Gemini SDK call failed: {exc}"

    def _generate_gemini_rest(self, prompt: str, api_key: str) -> tuple[list[ChatterMessage], str]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.config.provider.model}:generateContent?key={api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": self.config.provider.temperature,
                "maxOutputTokens": self.config.provider.max_output_tokens,
            },
        }
        data = json.dumps(payload).encode("utf-8")
        req = request.Request(url, data=data, headers={"Content-Type": "application/json"})
        try:
            with request.urlopen(req, timeout=self.config.provider.request_timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except error.URLError as exc:
            return [], f"Gemini REST call failed: {exc}"
        text = body.get("candidates", [{}])[0].get("content", {}).get("parts", [{}])[0].get("text", "")
        return self._parse_messages(text), "gemini_rest"

    def _generate_ollama(self, observation: Observation, memory: MemoryStore, followup_targets: list[str], requested_usernames: list[str]) -> tuple[list[ChatterMessage], str]:
        prompt = self._build_prompt(observation, memory, followup_targets, requested_usernames)
        images, image_hints = self._ollama_images(observation)
        
        if image_hints:
            hint_str = "Attached images: " + ", ".join(f"Image {i+1} is the {n}" for i, n in enumerate(image_hints)) + "."
            prompt += f"\n\n<MULTIMODAL_ATTACHMENTS>\n{hint_str}\n</MULTIMODAL_ATTACHMENTS>"

        cfg = self.config.provider
        payload: dict = {
            "model": cfg.model,
            "stream": False,
            "keep_alive": cfg.ollama_keep_alive,
            "think": cfg.ollama_think,  # False = instruct/non-thinking mode
            "options": {
                "temperature": cfg.temperature,
                "num_ctx": cfg.ollama_num_ctx,
                "top_p": cfg.ollama_top_p,
                "top_k": cfg.ollama_top_k,
                "min_p": cfg.ollama_min_p,
                "presence_penalty": cfg.ollama_presence_penalty,
                "repeat_penalty": cfg.ollama_repeat_penalty,
            },
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": images,
                }
            ],
        }
        base_url = cfg.ollama_base_url.rstrip("/")
        url = f"{base_url}/api/chat"
        req = request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
        try:
            with request.urlopen(req, timeout=cfg.request_timeout_seconds) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except error.HTTPError as exc:
            try:
                err_body = exc.read().decode("utf-8")
            except Exception:
                err_body = "could not read body"
            return [], f"Ollama API call failed: {exc} - Response: {err_body}"
        except error.URLError as exc:
            return [], f"Ollama API call failed: {exc}"
        text = body.get("message", {}).get("content", "") or ""
        # Strip any <think>...</think> blocks if model still emits them
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        return self._parse_messages(text), f"ollama:{cfg.model}"

    def _ollama_images(self, observation: Observation) -> tuple[list[str], list[str]]:
        images: list[str] = []
        hints: list[str] = []
        for name, path_str in [("Camera", observation.camera.image_path), ("Screen", observation.screen.screenshot_path)]:
            raw = self._safe_read_image_bytes(path_str)
            if raw:
                images.append(base64.b64encode(raw).decode("utf-8"))
                hints.append(name)
        return images, hints

    @staticmethod
    def _safe_read_image_bytes(path_str: str | None) -> bytes | None:
        """Read an image file safely — copies to a temp file first to avoid truncation from concurrent writes."""
        if not path_str:
            return None
        src = Path(path_str)
        if not src.exists() or src.stat().st_size < 100:
            return None
        try:
            # Copy to temp to avoid reading a partially-written file
            with tempfile.NamedTemporaryFile(suffix=src.suffix, delete=False) as tmp:
                tmp_path = Path(tmp.name)
                shutil.copy2(src, tmp_path)
            raw = tmp_path.read_bytes()
            tmp_path.unlink(missing_ok=True)
            return raw if len(raw) >= 100 else None
        except OSError:
            return None

    @staticmethod
    def _load_pil_image(path_str: str | None):
        """Load a PIL Image safely from a path that may be written to concurrently."""
        raw = GeminiClient._safe_read_image_bytes(path_str)
        if not raw:
            return None
        try:
            from PIL import Image
            return Image.open(io.BytesIO(raw))
        except Exception:
            return None

    def _build_prompt(self, observation: Observation, memory: MemoryStore, followup_targets: list[str], requested_usernames: list[str]) -> str:
        system = self.personality.system_prompt(self.config.persona)
        recent = "\n".join(f"- {item.kind}: {item.value}" for item in memory.recent(self.config.runtime.max_prompt_memories))
        # Greatly expand chat memory so 30-viewer rooms can actually read the full context window
        recent_chat = "\n".join(f"- {item.value}" for item in memory.recent_by_kind("chat_message", 40)) or "- none"
        chatter_state = "\n".join(f"- {item.value}" for item in memory.recent_by_kind("chatter_state", 15)) or "- none"
        mic_transcript = observation.transcript.text or "none"
        system_transcript = observation.system_audio.text or "none"
        title = observation.focus.window_title or "none"
        app = observation.focus.app_name or "unknown"
        notes = "\n".join(observation.notes) or "none"
        events = "\n".join(f"- {event.kind}: {event.detail}" for event in observation.events) or "- none"
        conversation = observation.conversation or {}
        topic_labels = ", ".join(conversation.get("current_topic_labels", [])) or "none"
        active_count = self.config.runtime.active_chatter_count
        relevant_chatters = self.personality.select_relevant_chatters(
            conversation.get("current_topic_labels", []),
            conversation.get("likely_targets", []),
            count=active_count,
        )
        if requested_usernames:
            requested_lower = {name.lower() for name in requested_usernames}
            relevant_chatters = [item for item in relevant_chatters if item["username"].lower() in requested_lower]
            if not relevant_chatters:
                relevant_chatters = [item for item in self.personality.roster(active_count) if item["username"].lower() in requested_lower]
        roster = json.dumps(relevant_chatters, indent=2)
        max_count = 1 if requested_usernames else self.config.runtime.active_chatter_count
        targets = ", ".join(followup_targets) if followup_targets else "none"
        requested = ", ".join(requested_usernames) if requested_usernames else "none"
        conversation_json = json.dumps(conversation, indent=2) if conversation else "{}"
        changed_channels = ", ".join(observation.changed_channels) or "none"
        channel_updated = json.dumps(observation.channel_updated_at, indent=2) if observation.channel_updated_at else "{}"
        return (
            f"""<SYSTEM_INSTRUCTIONS>
{system}

CRITICAL ROLEPLAY ENFORCEMENT & ANTI-REPETITION:
- You are a team of unique, opinionated Twitch viewers, NEVER an AI assistant.
- You must strictly adhere to the persona traits in your roster. Do not break character.
- READ THE <CHAT_HISTORY>. NEVER REPEAT A JOKE OR A REACTION THAT HAS ALREADY BEEN SAID. Try to be like a human chatter with differnt perpective about and being needy amd asking and entertatining
- BUILD CONTEXT: Banter with other chatters, argue with them, or ask follow-up questions to keep the chat organically moving forward. Do not just blindly react to the streamer in a vacuum.
- Pay microscopic attention to the screen, apps, and audio context. Comment on specific code, text, or game elements visible.

<STAGE_DIRECTOR_INSTRUCTIONS>
You are the Stage Director. Your absolute highest priority is to flawlessly understand the current situation END-TO-END without making ANY blind assumptions. 
Rigorously cross-reference the Stream Metadata, Live Microphone Audio, Background System Audio, Detected Events, and the Visual Screen state.

Deduce which of the following 8 Stages the stream is currently in based purely on hard evidence:
1. DIRECTED: Streamer explicitly talks to chat or asks for help. Analyze the screen and context to answer them accurately. If they are stuck, help them!
2. HYPE: Streamer succeeds, does something cool, or yells happily. Spam W, clutch, lets go.
3. FAIL: Streamer makes a mistake, dies, or sighs. ROAST THEM RELENTLESSLY. Spam L, rip, skill issue.
4. FRICTION: Streamer is noticeably stuck or confused. Backseat them or make fun of them, depending on your persona.
5. STORY: Streamer is talking for a long time. Listen and agree (real, true, based).
6. OBSERVATION: Streamer is completely quiet but actively doing something (coding, browsing, gaming). Look deeply at the screen and comment specifically on what they are currently building or looking at. Do not make generic comments; prove you see their exact screen.
7. SETUP: Streamer is just clicking around tabs, settings, or OBS. Complain about the stalling.
8. AMBIENT: Streamer is completely idle/AFK and nothing is happening. Drop brainrot, ask random questions, or talk to each other to keep the room alive.

You MUST think step-by-step and return a JSON object with this exact schema:
{{
  "detected_mode": "HYPE",
  "reasoning": "The streamer just wrote a sick algorithm and yelled 'let's go'.",
  "messages": [
    {{"username": "PixelRiot", "persona": "hype viewer", "text": "W CLUTCH BRO IS COOKING"}}
  ]
}}
</STAGE_DIRECTOR_INSTRUCTIONS>

The active chatter count for this room is {self.config.runtime.active_chatter_count}.
Only use usernames from the provided roster.
NEVER INCLUDE A TRADITIONAL AI RESPONSE. JUST output the JSON object structure.
Treat changed_channels and channel update times as freshness signals for what is happening right now versus older carried context.
</SYSTEM_INSTRUCTIONS>

<STREAM_METADATA>
Current app: {app}
Window title: {title}
Changed channels this snapshot: {changed_channels}
Channel update times:
{channel_updated}
Observer notes: {notes}
</STREAM_METADATA>

<LIVE_AUDIO_AND_EVENTS>
Microphone transcript: {mic_transcript}
System audio transcript: {system_transcript}
Detected events:
{events}
</LIVE_AUDIO_AND_EVENTS>

<CONVERSATION_STATE>
Conversation state JSON:
{conversation_json}
Conversation topic labels: {topic_labels}
Follow-up targets: {targets}
Requested chatter speakers: {requested}
</CONVERSATION_STATE>

<CHAT_HISTORY>
Recent chat thread:
{recent_chat}

Per-chatter continuity:
{chatter_state}

Recent memory:
{recent or '- none'}
</CHAT_HISTORY>

<AVAILABLE_ROSTER>
Relevant chatter roster for this moment:
{roster}
</AVAILABLE_ROSTER>
"""
        )

    def _parse_messages(self, text: str) -> list[ChatterMessage]:
        raw = (text or "").strip()
        if not raw:
            return []
        start = raw.find("{")
        end = raw.rfind("}")
        if start == -1 or end == -1:
            return []
        try:
            payload = json.loads(raw[start : end + 1])
        except json.JSONDecodeError:
            return []
        
        # Optionally, one could log payload.get("detected_mode") and payload.get("reasoning") here for tracing

        messages: list[ChatterMessage] = []
        for item in payload.get("messages", []):
            username = str(item.get("username", "")).strip()
            persona = str(item.get("persona", "")).strip()
            text_value = str(item.get("text", "")).strip().replace("\r", " ").replace("\n", " ")
            if not username or not text_value:
                continue
            messages.append(ChatterMessage(author=username, username=username, persona=persona, text=text_value[:180], reason="multi_chat_turn"))
        return messages
