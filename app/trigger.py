"""Trigger logic for expression check-ins: one question per mood episode.

Pure and testable: feed it (expression, confidence, timestamp)
observations from the continuous webcam analysis and it decides when
Rudy may interrupt.

Rules (spec, 2027-01-01, learning-robot update):
- Several basic expressions can trigger, configurable via
  TRIGGER_EXPRESSIONS. Aliases are one mood: anger=angry, sad=sadness,
  happy=happiness.
- An expression must hold at/above EXPRESSION_THRESHOLD for
  TRIGGER_HOLD_SECONDS (default ~5s) so one flickery frame never
  interrupts.
- No double text: once Rudy has checked in about a mood, that mood
  episode is handled. The same mood continuing — even long after the
  old cooldown — never triggers again. He only asks again when the
  expression changes to a *different* sustained mood.
- An episode resets after sustained neutral / no-face / below-threshold
  reads (TRIGGER_EPISODE_RESET_SECONDS, default 30s), or after a long
  gap with no observations at all (camera paused/off). Then the same
  mood can be a fresh episode and earn a fresh question.
- stay_quiet counts as handled: the episode is marked when the
  check-in triggers, whatever Rudy decides to say (or not say).
  Only a failed check-in (release_cooldown) un-marks it, so a delivery
  failure can retry instead of silently swallowing the episode.
- TRIGGER_COOLDOWN_SECONDS is still accepted for compatibility but no
  longer gates check-ins: the episode rule replaces it. A different
  sustained mood may ask right away; the same mood may not ask again
  at any cooldown expiry.
- Episode state is in-memory per user (POC): restarting the app
  resets episodes, so Rudy may ask once more about a mood he already
  asked about before the restart.
"""

import logging
import os
import time

logger = logging.getLogger(__name__)


def _env_float(name, default, low=None, high=None):
    try:
        value = float(os.getenv(name, str(default)))
    except ValueError:
        logger.warning("Invalid %s; using default %s", name, default)
        value = float(default)
    if low is not None:
        value = max(low, value)
    if high is not None:
        value = min(high, value)
    return value

DEFAULT_TRIGGER_EXPRESSIONS = (
    "anger,angry,sad,sadness,fear,disgust,surprise,happy,happiness"
)

# Aliases are the same mood episode: happy -> happiness is not a change.
_CANONICAL = {
    "anger": "angry", "angry": "angry",
    "sadness": "sad", "sad": "sad",
    "happiness": "happy", "happy": "happy",
    "fearful": "fear", "scared": "fear",
    "disgusted": "disgust",
    "surprised": "surprise",
}


def canonical(expression):
    expression = (expression or "").strip().lower()
    return _CANONICAL.get(expression, expression)


def trigger_expressions():
    return {
        label.strip().lower()
        for label in os.getenv("TRIGGER_EXPRESSIONS", DEFAULT_TRIGGER_EXPRESSIONS).split(",")
        if label.strip()
    }


def threshold():
    return _env_float("EXPRESSION_THRESHOLD", 0.5, 0.0, 1.0)


class TriggerTracker:
    """Per-user mood-episode state for continuous expression analysis."""

    def __init__(self, expressions=None, min_confidence=None,
                 hold_seconds=None, cooldown_seconds=None,
                 episode_reset_seconds=None):
        self.expressions = expressions if expressions is not None else trigger_expressions()
        self.min_confidence = threshold() if min_confidence is None else min_confidence
        self.hold_seconds = max(0.0, _env_float("TRIGGER_HOLD_SECONDS", 5, 0)
                                if hold_seconds is None else hold_seconds)
        # Accepted for compatibility; episode rule supersedes cooldown.
        self.cooldown_seconds = max(
            0.0, _env_float("TRIGGER_COOLDOWN_SECONDS", 300, 0)
            if cooldown_seconds is None else cooldown_seconds)
        self.episode_reset_seconds = max(
            0.0, _env_float("TRIGGER_EPISODE_RESET_SECONDS", 30, 0)
            if episode_reset_seconds is None else episode_reset_seconds)
        self._candidate = None        # canonical mood currently being held
        self._candidate_since = None  # timestamp the hold started
        self._episode = None          # canonical mood already checked in
        self._gap_since = None        # neutral/no-face/low-conf since
        self._last_observed_at = None
        self._last_trigger_at = None

    # -- internals -----------------------------------------------------
    def _note_observation(self, now):
        # A long silence (camera paused/off, app asleep) ends the
        # episode: whatever mood shows up next is a fresh one.
        if (self._last_observed_at is not None
                and now - self._last_observed_at > self.episode_reset_seconds):
            self._episode = None
            self._candidate = None
            self._candidate_since = None
            self._gap_since = None
        self._last_observed_at = now

    def _observe_gap(self, now):
        """Neutral / no-face / below-threshold: breaks holds, and a
        sustained gap resets the handled episode."""
        self._candidate = None
        self._candidate_since = None
        if self._gap_since is None:
            self._gap_since = now
        elif now - self._gap_since >= self.episode_reset_seconds:
            self._episode = None
        return False

    def _fire(self, mood, now):
        self._episode = mood
        self._last_trigger_at = now
        self._candidate = None
        self._candidate_since = None
        self._gap_since = None
        return True

    # -- public API ----------------------------------------------------
    def observe(self, expression, confidence, now=None):
        """Record one analyzed frame. Return True if Rudy should check in now."""
        now = time.monotonic() if now is None else now
        expression = (expression or "").lower()
        self._note_observation(now)

        if expression not in self.expressions or confidence < self.min_confidence:
            return self._observe_gap(now)

        mood = canonical(expression)
        self._gap_since = None

        if mood == self._episode:
            # Already asked about this mood episode. No double text,
            # however long it continues.
            self._candidate = None
            self._candidate_since = None
            return False

        if self._candidate != mood:
            self._candidate = mood
            self._candidate_since = now
            return False

        if now - self._candidate_since < self.hold_seconds:
            return False

        return self._fire(mood, now)

    def observe_no_face(self, now=None):
        """Record a frame with no face: counts toward episode reset."""
        now = time.monotonic() if now is None else now
        self._note_observation(now)
        return self._observe_gap(now)

    def manual(self, expression, confidence, now=None):
        """Manual snapshot check: immediate for a new/changed mood, but
        still no double text for the mood episode already handled."""
        now = time.monotonic() if now is None else now
        expression = (expression or "").lower()
        self._note_observation(now)
        if expression not in self.expressions or confidence < self.min_confidence:
            return False
        mood = canonical(expression)
        if mood == self._episode:
            return False
        return self._fire(mood, now)

    def release_cooldown(self):
        """Undo a trigger whose check-in failed to deliver, so the
        episode is not swallowed and a fresh hold can retry."""
        self._episode = None
        self._last_trigger_at = None
        self._candidate = None
        self._candidate_since = None
