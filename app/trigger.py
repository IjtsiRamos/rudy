"""Trigger logic for expression check-ins.

Pure and testable: feed it (expression, confidence, timestamp) observations
from the continuous webcam analysis and it decides when Rudy may interrupt.

Rules (spec, 2027-01-01):
- Several basic expressions can trigger, configurable via TRIGGER_EXPRESSIONS.
- An expression must hold at/above EXPRESSION_THRESHOLD for
  TRIGGER_HOLD_SECONDS (default ~5s) so one flickery frame never interrupts.
- After a check-in, a cooldown (TRIGGER_COOLDOWN_SECONDS, default 300s)
  prevents repeated interruptions.
"""

import os
import time

DEFAULT_TRIGGER_EXPRESSIONS = (
    "anger,angry,sad,sadness,fear,disgust,surprise,happy,happiness"
)


def trigger_expressions():
    return {
        label.strip().lower()
        for label in os.getenv("TRIGGER_EXPRESSIONS", DEFAULT_TRIGGER_EXPRESSIONS).split(",")
        if label.strip()
    }


def threshold():
    return float(os.getenv("EXPRESSION_THRESHOLD", "0.5"))


class TriggerTracker:
    """Per-user hold/cooldown state for continuous expression analysis."""

    def __init__(self, expressions=None, min_confidence=None,
                 hold_seconds=None, cooldown_seconds=None):
        self.expressions = expressions if expressions is not None else trigger_expressions()
        self.min_confidence = threshold() if min_confidence is None else min_confidence
        self.hold_seconds = (
            float(os.getenv("TRIGGER_HOLD_SECONDS", "5"))
            if hold_seconds is None else hold_seconds
        )
        self.cooldown_seconds = (
            float(os.getenv("TRIGGER_COOLDOWN_SECONDS", "300"))
            if cooldown_seconds is None else cooldown_seconds
        )
        self._candidate = None        # expression currently being held
        self._candidate_since = None  # timestamp the hold started
        self._last_trigger_at = None  # timestamp of last check-in

    def observe(self, expression, confidence, now=None):
        """Record one analyzed frame. Return True if Rudy should check in now."""
        now = time.monotonic() if now is None else now
        expression = (expression or "").lower()

        if expression not in self.expressions or confidence < self.min_confidence:
            self._candidate = None
            self._candidate_since = None
            return False

        if self._candidate != expression:
            self._candidate = expression
            self._candidate_since = now
            return False

        if now - self._candidate_since < self.hold_seconds:
            return False

        if (self._last_trigger_at is not None
                and now - self._last_trigger_at < self.cooldown_seconds):
            return False

        self._last_trigger_at = now
        # Require a fresh hold before the next possible check-in.
        self._candidate = None
        self._candidate_since = None
        return True

    def manual(self, expression, confidence, now=None):
        """Manual snapshot check: immediate, but still respects cooldown."""
        now = time.monotonic() if now is None else now
        expression = (expression or "").lower()
        if expression not in self.expressions or confidence < self.min_confidence:
            return False
        if (self._last_trigger_at is not None
                and now - self._last_trigger_at < self.cooldown_seconds):
            return False
        self._last_trigger_at = now
        self._candidate = None
        self._candidate_since = None
        return True
