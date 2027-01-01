"""Rolling multiclass expression timeline (numbers only, in memory).

Every analyzed frame contributes its full 7-class probability vector,
not just the winning label. Rudy's agent gets compact metrics + a
CSV-like table from this buffer (via the get_expression_timeline tool)
so a trigger is a *candidate* he judges with duration, transitions,
volatility and conversation context — not a command.

Privacy: probabilities and timestamps only. No images, ever. The
buffer is per-user, in-memory, and pruned to TIMELINE_WINDOW_SECONDS
(default 120s); restarting the app clears it.
"""

import os
import threading
import time
from collections import deque
from datetime import datetime, timezone

LABELS = ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise")


def _window_seconds():
    try:
        return max(10.0, float(os.getenv("TIMELINE_WINDOW_SECONDS", "120")))
    except ValueError:
        return 120.0


def normalize_probs(probabilities):
    """Coerce a dict/list probability vector to {label: float} summing ~1."""
    if probabilities is None:
        return None
    if isinstance(probabilities, dict):
        values = [float(probabilities.get(label, 0.0) or 0.0) for label in LABELS]
    else:
        values = [float(v) for v in list(probabilities)[:len(LABELS)]]
        values += [0.0] * (len(LABELS) - len(values))
    total = sum(max(0.0, v) for v in values)
    if total <= 0:
        return {label: 0.0 for label in LABELS}
    return {label: max(0.0, v) / total for label, v in zip(LABELS, values)}


def dominant(probabilities):
    if not probabilities:
        return None, 0.0
    label = max(LABELS, key=lambda name: probabilities.get(name, 0.0))
    return label, probabilities.get(label, 0.0)


class ExpressionTimeline:
    """Thread-safe rolling buffer of timestamped probability vectors."""

    def __init__(self, window_seconds=None):
        self.window_seconds = window_seconds or _window_seconds()
        self._rows = deque()  # {t, wall, probs|None, face_found}
        self._lock = threading.Lock()

    # -- recording -----------------------------------------------------
    def add(self, probabilities=None, face_found=True, now=None, wall=None):
        now = time.monotonic() if now is None else now
        wall = wall or datetime.now(timezone.utc)
        row = {"t": now, "wall": wall,
               "probs": normalize_probs(probabilities) if face_found else None,
               "face_found": bool(face_found and probabilities is not None)}
        with self._lock:
            self._rows.append(row)
            self._prune(now)
        return row

    def _prune(self, now):
        cutoff = now - self.window_seconds
        while self._rows and self._rows[0]["t"] < cutoff:
            self._rows.popleft()

    def rows(self, now=None):
        now = time.monotonic() if now is None else now
        with self._lock:
            self._prune(now)
            return [dict(r) for r in self._rows]

    # -- metrics -------------------------------------------------------
    def metrics(self, now=None):
        now = time.monotonic() if now is None else now
        rows = self.rows(now)
        face = [r for r in rows if r["face_found"]]
        result = {
            "window_seconds": self.window_seconds,
            "samples": len(rows),
            "face_samples": len(face),
            "face_coverage": round(len(face) / len(rows), 3) if rows else 0.0,
            "current": None, "current_streak_seconds": 0.0,
            "seconds_since_change": None,
            "per_mood": {}, "transitions": [], "transition_count": 0,
            "volatility": 0.0, "dominant_windows": {},
        }
        if not face:
            return result

        # Per-mood duration: each sample owns the interval to the next.
        durations = {label: 0.0 for label in LABELS}
        prob_sums = {label: 0.0 for label in LABELS}
        peaks = {label: 0.0 for label in LABELS}
        labels = []
        for i, row in enumerate(face):
            label, _ = dominant(row["probs"])
            labels.append(label)
            nxt = face[i + 1]["t"] if i + 1 < len(face) else now
            durations[label] += max(0.0, min(nxt - row["t"], 5.0))
            for name in LABELS:
                prob_sums[name] += row["probs"][name]
                peaks[name] = max(peaks[name], row["probs"][name])
        result["per_mood"] = {
            label: {"duration_seconds": round(durations[label], 2),
                    "mean_probability": round(prob_sums[label] / len(face), 3),
                    "peak_probability": round(peaks[label], 3)}
            for label in LABELS if durations[label] > 0 or peaks[label] >= 0.05
        }

        # Transitions + volatility (mean L1 distance between vectors).
        changes = []
        l1_total = 0.0
        for i in range(1, len(face)):
            l1_total += sum(abs(face[i]["probs"][n] - face[i - 1]["probs"][n])
                            for n in LABELS)
            if labels[i] != labels[i - 1]:
                changes.append({"from": labels[i - 1], "to": labels[i],
                                "seconds_ago": round(now - face[i]["t"], 2)})
        result["transitions"] = changes[-8:]
        result["transition_count"] = len(changes)
        result["volatility"] = round(l1_total / max(1, len(face) - 1), 3)

        # Current streak: consecutive same dominant label at the tail.
        current = labels[-1]
        streak_start = face[-1]["t"]
        for i in range(len(face) - 2, -1, -1):
            if labels[i] != current:
                break
            streak_start = face[i]["t"]
        result["current"] = current
        result["current_probability"] = round(face[-1]["probs"][current], 3)
        result["current_streak_seconds"] = round(now - streak_start, 2)
        result["seconds_since_change"] = (
            round(now - face[-1]["t"], 2) if not changes
            else changes[-1]["seconds_ago"])

        # Dominant mood by probability mass in recent windows.
        for span in (10, 30, 120):
            recent = [r for r in face if now - r["t"] <= span]
            if recent:
                mass = {label: sum(r["probs"][label] for r in recent)
                        for label in LABELS}
                label, value = dominant(mass)
                result["dominant_windows"][f"{span}s"] = {
                    "expression": label,
                    "mean_probability": round(value / len(recent), 3)}
        return result

    def csv_table(self, now=None, max_rows=40):
        """Compact CSV-like table, oldest->newest, downsampled evenly."""
        now = time.monotonic() if now is None else now
        face = [r for r in self.rows(now) if r["face_found"]]
        if len(face) > max_rows:
            step = len(face) / max_rows
            face = [face[int(i * step)] for i in range(max_rows)]
        lines = ["seconds_ago," + ",".join(LABELS)]
        for row in face:
            lines.append(
                f"{now - row['t']:.1f}," +
                ",".join(f"{row['probs'][label]:.2f}" for label in LABELS))
        return "\n".join(lines)

    def summary_text(self, now=None):
        m = self.metrics(now)
        if not m["face_samples"]:
            return "Expression timeline: no face reads in the window yet."
        per = "; ".join(
            f"{label} {v['duration_seconds']:.1f}s "
            f"(mean {v['mean_probability']:.0%}, peak {v['peak_probability']:.0%})"
            for label, v in sorted(
                m["per_mood"].items(),
                key=lambda kv: -kv[1]["duration_seconds"]))
        trans = ", ".join(
            f"{t['from']}->{t['to']} {t['seconds_ago']:.0f}s ago"
            for t in m["transitions"][-4:]) or "none"
        windows = ", ".join(
            f"{span}: {v['expression']} {v['mean_probability']:.0%}"
            for span, v in m["dominant_windows"].items())
        return (
            f"Expression timeline (last {m['window_seconds']:.0f}s, "
            f"{m['face_samples']} face reads, coverage "
            f"{m['face_coverage']:.0%}): current {m['current']} "
            f"({m.get('current_probability', 0):.0%}) for "
            f"{m['current_streak_seconds']:.1f}s; per-mood {per}; "
            f"dominant windows {windows}; transitions "
            f"{m['transition_count']} ({trans}); volatility "
            f"{m['volatility']:.2f} (0=steady, ~1=flickery).")

    def snapshot(self, now=None):
        """Frozen moment: metrics + full vector + CSV, numbers only."""
        now = time.monotonic() if now is None else now
        rows = self.rows(now)
        face = [r for r in rows if r["face_found"]]
        last = face[-1] if face else None
        return {
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "expression": dominant(last["probs"])[0] if last else None,
            "probabilities": (
                {k: round(v, 4) for k, v in last["probs"].items()}
                if last else {}),
            "metrics": self.metrics(now),
            "csv": self.csv_table(now),
        }
