from __future__ import annotations

import json
from pathlib import Path
from urllib import error, request

from ai_chatter.config import APP_DIR
from ai_chatter.env_tools import get_env_value


class GeminiRosterAgent:
    def __init__(self, model: str = "gemini-3-flash-preview", api_key_env: str = "GEMINI_API_KEY") -> None:
        self.model = model
        self.api_key_env = api_key_env
        self.dotenv_path = APP_DIR / ".env"

    def generate_chatters(self, count: int, existing_usernames: list[str]) -> list[dict]:
        api_key = get_env_value(self.api_key_env, self.dotenv_path)
        if not api_key or count <= 0:
            return []
        prompt = self._build_prompt(count, existing_usernames)
        text = self._generate_rest(prompt, api_key)
        return self._parse_chatters(text, existing_usernames, count)

    def _build_prompt(self, count: int, existing_usernames: list[str]) -> str:
        existing = ", ".join(existing_usernames[:200]) or "none"
        return f"""Generate exactly {count} new recurring livestream chatters as JSON array only.

Requirements:
- Do not use any username from this existing list: {existing}
- Make them feel like believable recurring Twitch/YouTube-style regulars
- Usernames must be unique, natural-looking, and not just random numbers
- Each chatter must have keys: username, archetype, voice, quirks, interests, avoids, activity_weight, reply_style
- quirks must be an array of exactly 3 short strings
- interests must be an array of exactly 3 labels chosen from: games, drama, setup, tech, social, reaction
- avoids must be an array of exactly 2 short strings
- activity_weight must be a number from 0.75 to 1.25
- Keep voice and reply_style concise but distinctive
- Keep archetypes varied
- Avoid repetitive usernames, repetitive archetypes, and repetitive styles
- Return JSON only, no markdown
"""

    def _generate_rest(self, prompt: str, api_key: str) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 1.0,
                "maxOutputTokens": 2200,
                "responseMimeType": "application/json",
            },
        }
        req = request.Request(url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
        try:
            with request.urlopen(req, timeout=35) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except error.URLError:
            return ""
        try:
            return body["candidates"][0]["content"]["parts"][0]["text"]
        except (KeyError, IndexError, TypeError):
            return ""

    def _parse_chatters(self, text: str, existing_usernames: list[str], requested_count: int) -> list[dict]:
        raw = (text or "").strip()
        if not raw:
            return []
        start = raw.find("[")
        end = raw.rfind("]")
        if start == -1 or end == -1:
            return []
        try:
            payload = json.loads(raw[start:end + 1])
        except json.JSONDecodeError:
            return []
        if not isinstance(payload, list):
            return []
        used = {name.lower() for name in existing_usernames}
        clean: list[dict] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            username = str(item.get("username", "")).strip()
            if not username or username.lower() in used:
                continue
            quirks = [str(value).strip() for value in item.get("quirks", []) if str(value).strip()][:3]
            interests = [str(value).strip().lower() for value in item.get("interests", []) if str(value).strip()][:3]
            avoids = [str(value).strip() for value in item.get("avoids", []) if str(value).strip()][:2]
            if len(quirks) < 3 or len(interests) < 3 or len(avoids) < 2:
                continue
            chatter = {
                "username": username,
                "archetype": str(item.get("archetype", "regular viewer")).strip() or "regular viewer",
                "voice": str(item.get("voice", "natural, chat-like")).strip() or "natural, chat-like",
                "quirks": quirks,
                "interests": interests,
                "avoids": avoids,
                "activity_weight": max(0.75, min(1.25, float(item.get("activity_weight", 1.0)))),
                "reply_style": str(item.get("reply_style", "reactive, brief")).strip() or "reactive, brief",
            }
            clean.append(chatter)
            used.add(username.lower())
            if len(clean) >= requested_count:
                break
        return clean
