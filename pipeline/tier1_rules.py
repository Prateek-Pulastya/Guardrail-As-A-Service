"""
Tier 1: Rule-based guardrail engine.
Sub-millisecond. No model inference. Fail fast.
"""

import re
import time
from dataclasses import dataclass, field
from typing import Optional

import ahocorasick


@dataclass
class Tier1Result:
    blocked: bool
    reason: Optional[str] = None
    matched_rule: Optional[str] = None
    latency_ms: float = 0.0


class Tier1Engine:
    def __init__(self, config: dict):
        cfg = config.get("tier1", {})
        self.max_input_length: int = cfg.get("max_input_length", 4096)

        # Build Aho-Corasick automaton for blocklist (O(n) multi-pattern match)
        self._automaton = ahocorasick.Automaton()
        for idx, phrase in enumerate(cfg.get("blocklist", [])):
            self._automaton.add_word(phrase.lower(), (idx, phrase))
        if self._automaton:
            self._automaton.make_automaton()

        # Compile regex patterns
        self._patterns: list[tuple[str, re.Pattern, str]] = []
        for p in cfg.get("patterns", []):
            compiled = re.compile(p["pattern"], re.IGNORECASE | re.MULTILINE)
            self._patterns.append((p["name"], compiled, p.get("description", "")))

    def validate(self, text: str) -> Tier1Result:
        start = time.perf_counter()

        # 1. Length check
        if len(text) > self.max_input_length:
            return Tier1Result(
                blocked=True,
                reason="Input exceeds maximum allowed length",
                matched_rule="max_input_length",
                latency_ms=_elapsed_ms(start),
            )

        lowered = text.lower()

        # 2. Blocklist via Aho-Corasick
        if self._automaton:
            for _, (_, phrase) in self._automaton.iter(lowered):
                return Tier1Result(
                    blocked=True,
                    reason=f"Blocklisted phrase detected: '{phrase}'",
                    matched_rule="blocklist",
                    latency_ms=_elapsed_ms(start),
                )

        # 3. Regex patterns
        for name, pattern, description in self._patterns:
            match = pattern.search(text)
            if match:
                return Tier1Result(
                    blocked=True,
                    reason=description,
                    matched_rule=name,
                    latency_ms=_elapsed_ms(start),
                )

        return Tier1Result(blocked=False, latency_ms=_elapsed_ms(start))


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000
