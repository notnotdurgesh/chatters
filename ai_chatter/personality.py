from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from ai_chatter.config import CHATTERS_PATH, GENERATED_CHATTERS_PATH, PersonaConfig
from ai_chatter.roster_agent import GeminiRosterAgent


class PersonalityEngine:
    def __init__(self, roster_path: Path = CHATTERS_PATH, generated_roster_path: Path = GENERATED_CHATTERS_PATH, use_ai_roster_agent: bool = True) -> None:
        self.roster_path = roster_path
        self.generated_roster_path = generated_roster_path
        self.base_chatters = self._normalize_chatters(json.loads(self.roster_path.read_text(encoding="utf-8")))
        self.generated_chatters = self._load_generated_chatters()
        self.use_ai_roster_agent = use_ai_roster_agent
        self.roster_agent = GeminiRosterAgent() if use_ai_roster_agent else None
        self.topic_keywords = {
            "games": ["game", "match", "rank", "aim", "boss", "fps", "queue", "loadout", "clutch", "spawn", "round", "level", "fight", "enemy", "win", "lose"],
            "drama": ["drama", "beef", "exposed", "controversy", "crazy", "wild", "clip", "react", "youtube", "xqc", "tweet", "cancel", "story", "tea"],
            "setup": ["obs", "scene", "mic", "audio", "capture", "webcam", "settings", "lag", "bitrate", "overlay", "setup", "browser source", "discord", "monitor"],
            "tech": ["code", "python", "build", "error", "debug", "terminal", "repo", "commit", "api", "model", "script"],
            "social": ["chat", "guys", "yall", "you all", "someone", "anyone", "what do you think", "should i", "did you see", "tell me"],
            "reaction": ["watching", "video", "song", "movie", "clip", "trailer", "stream", "sound", "he said", "she said"],
        }
        self.username_left = [
            "Aero", "Amber", "Arc", "Basil", "Blip", "Blue", "Cinder", "Circuit", "Comet", "Cove", "Crate", "Drift", "Echo", "Ember",
            "Fable", "Flint", "Flux", "Frost", "Glint", "Harbor", "Hollow", "Ivy", "Jade", "Jolt", "Kite", "Lattice", "Lemon", "Luna",
            "Maple", "Mint", "Mirth", "Nori", "Nova", "Patch", "Pebble", "Pixel", "Quartz", "Queue", "Ripple", "Sable", "Signal", "Solar",
            "Static", "Tidal", "Velvet", "Vivid", "Vox", "Willow", "Wisp", "Zenith"
        ]
        self.username_right = [
            "Bloom", "Byte", "Circuit", "Cove", "Draft", "Drift", "Field", "Flare", "Frame", "Grove", "Harbor", "Haze", "Jolt", "Knot",
            "Lane", "Leaf", "Light", "Line", "Loops", "Loom", "Matrix", "Mingle", "Nest", "Orbit", "Patch", "Ping", "Pulse", "Rift",
            "Riot", "Root", "Signal", "Spark", "Tape", "Theory", "Thread", "Vale", "Vault", "Vector", "Vibe", "Wave", "Wharf", "Wire"
        ]
        self.archetypes = [
            "supportive regular", "dry funny regular", "curious regular", "clip-brained regular", "quiet observer", "hype regular", "builder regular",
            "late-night regular", "soft-spoken regular", "chaos regular", "helpful regular", "story regular"
        ]
        self.voices = [
            "soft, observant, warm, notices tone shifts quickly",
            "quick, amused, momentum-driven, likes punchy chat lines",
            "curious, grounded, asks natural follow-up questions",
            "dry, clever, likes efficient one-liners",
            "calm, analytic, only speaks when there is signal",
            "friendly, playful, reacts like a real long-time viewer",
            "supportive, chatty, good at diffusing awkward moments",
            "low-ego, practical, concise when helping"
        ]
        self.reply_styles = [
            "soft support, room-reading, gentle teasing",
            "short hype spikes, momentum reactions",
            "tight diagnostics, practical suggestions",
            "deadpan callbacks, small jokes",
            "natural follow-up questions, curious checks",
            "steady room commentary, grounded reads",
            "inside-joke energy, recurring bits, playful nudges"
        ]
        self.quirk_pool = [
            "uses lowercase often", "types fast when excited", "asks one sharp follow-up", "does not write essays", "likes small callbacks",
            "rarely overreacts", "shows up for clutch moments", "likes saying 'wait'", "likes saying 'fair'", "diffuses tension",
            "quiet until something really happens", "likes tiny running bits", "sounds like a long-time lurker turned regular",
            "drops clean one-liners", "good at noticing scuff", "encouraging without sounding fake"
        ]
        self.avoid_pool = [
            "dogpiling", "hard backseating", "forced hype", "doomposting", "mean teasing", "overexplaining", "spam", "fake certainty"
        ]
        self.interest_sets = [
            ["games", "reaction", "social"],
            ["tech", "setup", "social"],
            ["drama", "reaction", "social"],
            ["setup", "tech", "games"],
            ["reaction", "social", "tech"],
            ["games", "drama", "reaction"],
            ["social", "setup", "reaction"],
            ["tech", "drama", "social"],
        ]

    def _normalize_chatters(self, payload: list[dict]) -> list[dict]:
        normalized: list[dict] = []
        for item in payload:
            normalized.append(
                {
                    "username": item.get("username", "regular"),
                    "archetype": item.get("archetype", "regular viewer"),
                    "voice": item.get("voice", "natural, chat-like"),
                    "quirks": list(item.get("quirks", [])),
                    "interests": list(item.get("interests", ["social"])),
                    "avoids": list(item.get("avoids", [])),
                    "activity_weight": float(item.get("activity_weight", 1.0)),
                    "reply_style": item.get("reply_style", "reactive, brief"),
                }
            )
        return normalized

    def _load_generated_chatters(self) -> list[dict]:
        if not self.generated_roster_path.exists():
            return []
        try:
            payload = json.loads(self.generated_roster_path.read_text(encoding="utf-8") or "[]")
        except json.JSONDecodeError:
            return []
        return self._normalize_chatters(payload if isinstance(payload, list) else [])

    def roster(self, count: int | None = None) -> list[dict]:
        if count is None:
            return list(self.base_chatters + self.generated_chatters)
        count = max(1, int(count))
        self._ensure_generated_roster(count)
        roster = self.base_chatters + self.generated_chatters
        return roster[:count]

    def system_prompt(self, persona: PersonaConfig) -> str:
        return (
            f"You are simulating a live Twitch-style chat room, not a single assistant. "
            f"Overall room identity: {persona.name}. Role: {persona.role}. Style: {persona.style}. "
            f"Humor: {persona.humor}. Energy: {persona.energy}. "
            f"Boundaries: {' '.join(persona.boundaries)}"
        )

    def topic_labels_for_text(self, text: str) -> list[str]:
        lowered = (text or "").lower()
        if not lowered:
            return []
        scores: dict[str, int] = {}
        for label, keywords in self.topic_keywords.items():
            score = sum(1 for keyword in keywords if keyword in lowered)
            if score:
                scores[label] = score
        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        return [label for label, _ in ranked[:3]]

    def select_relevant_chatters(self, topic_labels: list[str], likely_targets: list[str], count: int = 4) -> list[dict]:
        weighted: list[tuple[float, dict]] = []
        target_set = {name.lower() for name in likely_targets}
        active_topics = {label.lower() for label in topic_labels}
        pool = self.roster(count) # Get the initial pool of chatters
        for chatter in pool:
            # Baseline activity weight + random jitter ensures everyone gets a turn independently
            score = chatter.get("activity_weight", 1.0) + random.uniform(0.0, 2.5)
            if chatter["username"].lower() in target_set:
                score += 5.0
            for topic in active_topics:
                if topic in [i.lower() for i in chatter.get("interests", [])]:
                    score += 1.5
            weighted.append((score, chatter))
        weighted.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in weighted[:count]]

    def _ensure_generated_roster(self, count: int) -> None:
        needed = max(0, count - len(self.base_chatters))
        if needed <= len(self.generated_chatters):
            return
        used_names = {item["username"].lower() for item in self.base_chatters + self.generated_chatters}
        missing = needed - len(self.generated_chatters)
        if missing > 0 and self.roster_agent is not None:
            ai_generated = self.roster_agent.generate_chatters(missing, [item["username"] for item in self.base_chatters + self.generated_chatters])
            for chatter in self._normalize_chatters(ai_generated):
                if chatter["username"].lower() in used_names:
                    continue
                self.generated_chatters.append(chatter)
                used_names.add(chatter["username"].lower())
        for index in range(len(self.generated_chatters), needed):
            chatter = self._generate_chatter(index, used_names)
            self.generated_chatters.append(chatter)
            used_names.add(chatter["username"].lower())
        self.generated_roster_path.parent.mkdir(parents=True, exist_ok=True)
        self.generated_roster_path.write_text(json.dumps(self.generated_chatters, indent=2), encoding="utf-8")

    def _generate_chatter(self, index: int, used_names: set[str]) -> dict:
        seed = f"pulsechat-generated-{index}"
        rng = random.Random(self._seed_to_int(seed))
        username = self._generate_unique_username(index, used_names, rng)
        interests = list(self.interest_sets[index % len(self.interest_sets)])
        rng.shuffle(interests)
        quirks = self._pick_unique(self.quirk_pool, 3, rng)
        avoids = self._pick_unique(self.avoid_pool, 2, rng)
        return {
            "username": username,
            "archetype": self.archetypes[index % len(self.archetypes)],
            "voice": self.voices[index % len(self.voices)],
            "quirks": quirks,
            "interests": interests,
            "avoids": avoids,
            "activity_weight": round(0.78 + ((index * 37) % 45) / 100.0, 2),
            "reply_style": self.reply_styles[index % len(self.reply_styles)],
        }

    def _generate_unique_username(self, index: int, used_names: set[str], rng: random.Random) -> str:
        combos = len(self.username_left) * len(self.username_right)
        for attempt in range(combos + 32):
            left = self.username_left[(index + attempt + rng.randint(0, len(self.username_left) - 1)) % len(self.username_left)]
            right = self.username_right[(index * 3 + attempt + rng.randint(0, len(self.username_right) - 1)) % len(self.username_right)]
            username = f"{left}{right}"
            if left.lower() == right.lower():
                continue
            if username.lower() not in used_names:
                return username
        suffix = 1
        base = f"{self.username_left[index % len(self.username_left)]}{self.username_right[index % len(self.username_right)]}"
        while f"{base}{suffix}".lower() in used_names:
            suffix += 1
        return f"{base}{suffix}"

    def _pick_unique(self, values: list[str], count: int, rng: random.Random) -> list[str]:
        pool = list(values)
        rng.shuffle(pool)
        return pool[:count]

    def _seed_to_int(self, seed: str) -> int:
        return int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:16], 16)
