from __future__ import annotations

from copy import deepcopy
import random
import time
from collections import deque

from ai_chatter.config import AppConfig
from ai_chatter.generation_pool import GenerationResult
from ai_chatter.models import ChatterMessage, Observation
from ai_chatter.persistence import MemoryStore
from ai_chatter.personality import PersonalityEngine
from ai_chatter.provider import GeminiClient


class ChatterBrain:
    def __init__(self, config: AppConfig, memory: MemoryStore, personality: PersonalityEngine, provider: GeminiClient) -> None:
        self.config = config
        self.memory = memory
        self.personality = personality
        self.provider = provider
        self.last_message_at = 0.0
        self.last_focus_signature = ""
        self.last_provider_error = ""
        self.recent_texts: list[str] = []
        self.user_last_spoke_at: dict[str, float] = {}
        self.recent_speakers: list[str] = []
        self.pending_messages: deque[tuple[float, ChatterMessage]] = deque()
        self.user_styles: dict[str, dict[str, str]] = {}
        self.last_trace: dict[str, object] = {}
        self.pending_generation_requests: list[dict[str, object]] = []

    def process(self, observation: Observation) -> list[ChatterMessage]:
        self.pending_generation_requests = []
        self._remember_observation(observation)
        now = time.time()
        cooldown = self._cooldown_seconds(observation)
        convo_should_reply = observation.conversation.get("should_reply", False) if observation.conversation else False
        direct_address_score = observation.conversation.get("direct_address_score", 0.0) if observation.conversation else 0.0
        self.last_trace = {
            "cooldown_seconds": cooldown,
            "seconds_since_last_message": round(now - self.last_message_at, 2) if self.last_message_at else None,
            "conversation_should_reply": convo_should_reply,
            "direct_address_score": direct_address_score,
            "pending_before": len(self.pending_messages),
            "recent_speakers": list(self.recent_speakers[-4:]),
        }
        queued = self._pop_due_pending()
        if queued:
            self.last_trace.update({
                "decision": "released_pending",
                "released_usernames": [message.username for message in queued],
                "pending_after": len(self.pending_messages),
            })
            return queued

        should_generate = self._should_generate(observation, now=now, cooldown=cooldown)
        self.last_trace["should_generate"] = should_generate
        if not should_generate:
            self.last_trace.update({
                "decision": "stay_quiet",
                "pending_after": len(self.pending_messages),
            })
            return []

        followup_targets = observation.conversation.get("likely_targets", []) if observation.conversation else self._followup_targets(observation)
        planned_usernames = self._plan_independent_chatters(observation, followup_targets)
        for username in planned_usernames:
            self.pending_generation_requests.append({
                "observation": deepcopy(observation),
                "followup_targets": list(followup_targets),
                "requested_usernames": [username],
                "context_version": observation.context_version,
            })
        self.last_trace.update({
            "decision": "dispatch_generation",
            "followup_targets": followup_targets,
            "planned_usernames": planned_usernames,
            "request_count": len(self.pending_generation_requests),
            "pending_after": len(self.pending_messages),
        })
        return []

    def accept_generation_result(self, result: GenerationResult, current_context_version: int) -> list[ChatterMessage]:
        latency_ms = int((result.finished_at - result.submitted_at) * 1000)
        self.last_trace = {
            "job_id": result.job_id,
            "context_version": result.context_version,
            "latency_ms": latency_ms,
            "provider_result": result.source,
            "requested_usernames": result.requested_usernames,
            "raw_message_count": len(result.messages),
            "pending_before": len(self.pending_messages),
        }
        if result.context_version + 6 < current_context_version and not result.observation.transcript.text:
            self.last_trace.update({
                "decision": "dropped_stale_generation",
                "current_context_version": current_context_version,
                "pending_after": len(self.pending_messages),
            })
            return []
        if not result.messages:
            self.last_provider_error = result.source
            self.last_trace.update({
                "decision": "provider_returned_none",
                "pending_after": len(self.pending_messages),
            })
            return []
        filtered = self._filter_messages(result.messages, result.followup_targets, result.observation)
        self.last_trace.update({
            "filtered_message_count": len(filtered),
            "filtered_usernames": [message.username for message in filtered],
        })
        if not filtered:
            self.last_trace.update({
                "decision": "all_messages_filtered",
                "pending_after": len(self.pending_messages),
            })
            return []
        self.last_provider_error = ""
        self.last_focus_signature = self._focus_signature(result.observation)
        self._enqueue_messages(filtered, result.observation, result.source)
        released = self._pop_due_pending()
        self.last_trace.update({
            "decision": "generated_and_enqueued",
            "released_usernames": [message.username for message in released],
            "pending_after": len(self.pending_messages),
        })
        return released

    def _plan_independent_chatters(self, observation: Observation, followup_targets: list[str]) -> list[str]:
        conversation = observation.conversation or {}
        topic_labels = conversation.get("current_topic_labels", [])
        relevant = self.personality.select_relevant_chatters(
            topic_labels,
            followup_targets,
            count=self.config.runtime.active_chatter_count,
        )
        direct_address_score = float(conversation.get("direct_address_score", 0.0))
        topic_score = float(conversation.get("current_topic_score", 0.0))
        should_reply = bool(conversation.get("should_reply", False))
        now = time.time()

        urgency = 0.2
        if should_reply:
            urgency += 0.18
        urgency += min(0.32, direct_address_score * 0.45)
        urgency += min(0.18, topic_score * 0.2)
        if observation.transcript.text:
            urgency += 0.12
        if any(event.kind in {"STREAMER_QUESTION", "CHAT_DIRECTED_SPEECH", "LIKELY_FRICTION"} for event in observation.events):
            urgency += 0.18

        picks: list[tuple[float, str]] = []
        for chatter in relevant:
            username = chatter["username"]
            weight = float(chatter.get("activity_weight", 1.0))
            interests = {item.lower() for item in chatter.get("interests", [])}
            overlap = len(interests.intersection({label.lower() for label in topic_labels}))
            score = 0.18 + urgency
            score += min(0.35, weight * 0.12)
            score += overlap * 0.16
            if username in followup_targets:
                score += 0.42
            # Strong anti-repeat: penalize chatters who just spoke
            if username in self.recent_speakers[-3:]:
                score -= 0.55
            if username in self.recent_speakers[-1:]:
                score -= 0.25  # extra penalty for THE most recent speaker
            time_since = now - self.user_last_spoke_at.get(username, 0.0)
            if time_since < 8.0:
                score -= 0.6
            # Rotation bonus: reward chatters who haven't spoken in a while
            elif time_since > 30.0 or username not in self.user_last_spoke_at:
                score += 0.3
            score += random.uniform(-0.16, 0.18)
            score = max(0.03, min(0.98, score))
            if random.random() < score:
                picks.append((score, username))

        if not picks and relevant:
            # Fallback: pick a random chatter, not always the first one
            picks.append((1.0, random.choice(relevant)["username"]))

        picks.sort(key=lambda item: item[0], reverse=True)
        
        # Scale the number of reacting chatters dynamically based on the configured room size and stream activity
        if not observation.transcript.text and not should_reply and not observation.events:
            # Dead silence: Chat is idle, but allow a slice of the room (e.g., 20% to 30%) to talk to each other to keep the stream alive
            limit = max(1, int(self.config.runtime.active_chatter_count * 0.3))
        elif any(event.kind in {"STREAMER_QUESTION", "CHAT_DIRECTED_SPEECH"} for event in observation.events):
            limit = self.config.runtime.active_chatter_count # Eruption: Everyone reacts if explicitly asked!
        else:
            # Base reaction scales organically with urgency, ensuring huge rooms feel alive when things happen
            limit = max(2, int(self.config.runtime.active_chatter_count * min(1.0, urgency * 1.5)))
            
        limit = min(limit, self.config.runtime.active_chatter_count)
        return [username for _, username in picks[:limit]]

    def _enqueue_messages(self, messages: list[ChatterMessage], observation: Observation, source: str) -> None:
        now = time.time()
        base_delay = 0.0
        for message in messages:
            message.reason = self._reason(observation, source)
            # Create a rapid, organic 'waterfall' stagger so concurrent replies feel like live chat, not instant robotic bursts
            self.pending_messages.append((now + base_delay, message))
            base_delay += random.uniform(0.6, 2.2)

    def _pop_due_pending(self) -> list[ChatterMessage]:
        now = time.time()
        if not self.pending_messages:
            return []
        scheduled, message = self.pending_messages[0]
        if scheduled > now:
            return []
        self.pending_messages.popleft()
        self._commit_message(message, now)
        return [message]

    def _commit_message(self, message: ChatterMessage, now: float) -> None:
        self.last_message_at = now
        self.recent_texts.append(message.text)
        self.recent_texts = self.recent_texts[-20:]
        self.user_last_spoke_at[message.username] = now
        self.recent_speakers.append(message.username)
        self.recent_speakers = self.recent_speakers[-8:]
        self.memory.remember("chat_message", f"{message.username}: {message.text}")
        self._remember_chatter_state(message)

    def _remember_chatter_state(self, message: ChatterMessage) -> None:
        tone = "excited" if any(c in message.text for c in "!?") else "steady"
        if len(message.text) < 45:
            tone += ", short"
        state = f"{message.username} | persona={message.persona or 'regular'} | recent_tone={tone}"
        self.memory.remember("chatter_state", state)
        self.user_styles[message.username] = {"persona": message.persona or "regular", "recent_tone": tone}

    def _filter_messages(self, messages: list[ChatterMessage], followup_targets: list[str], observation: Observation) -> list[ChatterMessage]:
        now = time.time()
        filtered: list[ChatterMessage] = []
        seen_users: set[str] = set()
        relevant_chatters = {name.lower() for name in observation.conversation.get("relevant_chatters", [])} if observation.conversation else set()
        for message in messages:
            if message.text in self.recent_texts:
                continue
            if len(message.text.strip()) < 4:
                continue
            if message.username in seen_users:
                continue
            if relevant_chatters and message.username.lower() not in relevant_chatters:
                continue
            min_gap = 4 if message.username in followup_targets else 8
            if now - self.user_last_spoke_at.get(message.username, 0.0) < min_gap:
                continue
            seen_users.add(message.username)
            filtered.append(message)
        if followup_targets and not any(msg.username in followup_targets for msg in filtered):
            for message in messages:
                if message.username in followup_targets and message.text not in self.recent_texts:
                    filtered.insert(0, message)
                    break
        deduped: list[ChatterMessage] = []
        used_users: set[str] = set()
        for message in filtered:
            if message.username in used_users:
                continue
            used_users.add(message.username)
            deduped.append(message)
        return deduped[:2]

    def _followup_targets(self, observation: Observation) -> list[str]:
        if not observation.transcript.text:
            return []
        transcript_lower = observation.transcript.text.lower()
        roster_names = [item["username"] for item in self.personality.roster(self.config.runtime.active_chatter_count)]
        explicit = [name for name in roster_names if name.lower() in transcript_lower]
        if explicit:
            return explicit[:2]
        return list(dict.fromkeys(reversed(self.recent_speakers)))[:2]

    def _remember_observation(self, observation: Observation) -> None:
        focus = observation.focus
        if focus.app_name != "unknown":
            self.memory.remember("app_focus", f"{focus.app_name} | {focus.window_title}")
        if observation.transcript.text and observation.conversation.get("source_confidence", {}).get("microphone", 0.0) >= 0.55:
            self.memory.remember("spoken_words", observation.transcript.text[:220])
        if observation.system_audio.text and observation.conversation.get("source_confidence", {}).get("system_audio", 0.0) >= 0.65:
            self.memory.remember("system_audio_words", observation.system_audio.text[:220])
        if observation.conversation:
            topic = observation.conversation.get("current_topic", "")
            if topic and observation.conversation.get("current_topic_score", 0.0) >= 0.45:
                self.memory.remember("topic", topic)
            labels = ", ".join(observation.conversation.get("current_topic_labels", []))
            if labels:
                self.memory.remember("topic_labels", labels)
        for event in observation.events:
            self.memory.remember("event", f"{event.kind} | {event.detail[:140]}")

    def _should_generate(self, observation: Observation, now: float | None = None, cooldown: int | None = None) -> bool:
        now = time.time() if now is None else now
        cooldown = self._cooldown_seconds(observation) if cooldown is None else cooldown
        time_since_last = now - self.last_message_at

        # Hard block for incredibly fast back-to-back generation, unless highly addressed
        direct_address_score = observation.conversation.get("direct_address_score", 0.0) if observation.conversation else 0.0
        if time_since_last < 2.0 and direct_address_score < 0.5:
            return False

        # If streamer is completely AFK, do not generate
        if any(event.kind == "STREAMER_AFK" for event in observation.events):
            return False

        # Calculate logical priority score
        score = 0.0
        
        # Audio signals (highest priority)
        if observation.transcript.text:
            score += 80.0
            if direct_address_score >= 0.3:
                score += 50.0

        if observation.system_audio.text:
            score += 20.0

        # Event signals
        for event in observation.events:
            if event.kind == "STREAMER_QUESTION":
                score += 100.0
            elif event.kind == "CHAT_DIRECTED_SPEECH":
                score += 100.0
            elif event.kind == "LIKELY_FRICTION":
                score += 60.0
            elif event.kind == "STREAMER_SPOKE":
                score += 20.0
            elif event.kind == "APP_SWITCH":
                score += 5.0
            elif event.kind == "DEEP_FOCUS":
                score += 5.0
            elif event.kind == "QUIET_STRETCH":
                score += 10.0

        # Conversation continuity
        convo_should_reply = observation.conversation.get("should_reply", False) if observation.conversation else False
        topic_score = observation.conversation.get("current_topic_score", 0.0) if observation.conversation else 0.0
        if convo_should_reply and topic_score >= 0.4:
            score += 40.0

        # Cooldown scaling (score requirement drops as time passes)
        # If time_since_last == cooldown, requirement is 100.
        # If time_since_last == 0, requirement is infinite.
        if time_since_last < cooldown:
            required_threshold = 100.0 + ((cooldown - time_since_last) * 10.0)
        else:
            required_threshold = 100.0 - ((time_since_last - cooldown) * 2.0)
            
        # Hard floor for minimum threshold to avoid absolute spam in silence
        required_threshold = max(20.0, required_threshold)

        # Ambient spontaneous chatter (high probability random triggers if score is insufficient but time has passed)
        if score < required_threshold and time_since_last > cooldown * 1.5:
            if observation.focus.window_title or observation.system_audio.text:
                if random.random() < 0.6:
                    return True
            if time_since_last > cooldown * 3.0 and random.random() < 0.85:
                return True

        return score >= required_threshold

    def _cooldown_seconds(self, observation: Observation) -> int:
        mode = self.config.runtime.cadence_mode
        if mode == "active":
            return max(5, self.config.runtime.chatter_cooldown_seconds - 8)
        if mode == "calm":
            return self.config.runtime.chatter_cooldown_seconds + 10
        if any(event.kind in {"LIKELY_FRICTION", "STREAMER_QUESTION", "STREAMER_SPOKE", "CHAT_DIRECTED_SPEECH"} for event in observation.events):
            return max(4, self.config.runtime.chatter_cooldown_seconds - 9)
        return self.config.runtime.chatter_cooldown_seconds

    def _focus_signature(self, observation: Observation) -> str:
        return f"{observation.focus.app_name}|{observation.focus.window_title}"

    def _reason(self, observation: Observation, source: str) -> str:
        if observation.transcript.text:
            return f"mic_transcript:{source}"
        if observation.events:
            return f"event_reaction:{source}"
        return f"ambient_chatter:{source}"
