"""
Tier 2: Lightweight ML classifier for semantic injection detection.
Uses DeBERTa-v3-small quantized to ONNX. Target: < 10ms per inference.

Model download (run once):
    python -m pipeline.tier2_classifier --download
"""

import argparse
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class Tier2Result:
    blocked: bool
    score: float  # injection probability 0.0 - 1.0
    latency_ms: float = 0.0
    reason: Optional[str] = None


class Tier2Classifier:
    def __init__(self, config: dict):
        cfg = config.get("tier2", {})
        self.threshold: float = cfg.get("threshold", 0.75)
        self.max_tokens: int = cfg.get("max_tokens", 256)
        model_path = Path(cfg.get("model_path", "models/deberta_onnx"))

        self._session = None
        self._tokenizer = None
        self._available = False

        if not model_path.exists() or not any(model_path.iterdir()):
            logger.warning(
                "Tier 2 model not found at '%s'. "
                "Run `python -m pipeline.tier2_classifier --download` to fetch it. "
                "Tier 2 checks will be SKIPPED until model is available.",
                model_path,
            )
            return

        self._load_model(model_path)

    def _load_model(self, model_path: Path):
        try:
            from optimum.onnxruntime import ORTModelForSequenceClassification
            from transformers import AutoTokenizer, pipeline as hf_pipeline

            self._tokenizer = AutoTokenizer.from_pretrained(
                str(model_path), use_fast=False
            )
            self._tokenizer.model_input_names = ["input_ids", "attention_mask"]

            ort_model = ORTModelForSequenceClassification.from_pretrained(
                str(model_path), export=False, subfolder="onnx"
            )

            self._pipeline = hf_pipeline(
                task="text-classification",
                model=ort_model,
                tokenizer=self._tokenizer,
                truncation=True,
                max_length=self.max_tokens,
            )
            self._available = True
            logger.info("Tier 2 classifier loaded from %s", model_path)

        except Exception as e:
            logger.error("Failed to load Tier 2 model: %s — Tier 2 will be skipped", e)

    def validate(self, text: str) -> Tier2Result:
        start = time.perf_counter()

        if not self._available:
            # Fail open — Tier 1 is the safety net if Tier 2 unavailable
            return Tier2Result(blocked=False, score=0.0, latency_ms=_elapsed_ms(start))

        try:
            result = self._pipeline(text)[0]
            # Labels: SAFE / INJECTION (ProtectAI model convention)
            label = result["label"].upper()
            score = float(result["score"])

            # Normalize: if label is INJECTION, score = injection probability
            # if label is SAFE, injection probability = 1 - score
            injection_score = score if label == "INJECTION" else 1.0 - score

            blocked = injection_score >= self.threshold
            return Tier2Result(
                blocked=blocked,
                score=injection_score,
                latency_ms=_elapsed_ms(start),
                reason="ML classifier flagged input as likely prompt injection"
                if blocked
                else None,
            )

        except Exception as e:
            logger.error("Tier 2 inference error: %s", e)
            return Tier2Result(blocked=False, score=0.0, latency_ms=_elapsed_ms(start))


def _softmax(x):
    import numpy as np
    e = np.exp(x - np.max(x))
    return e / e.sum()


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000


# ── CLI: download + convert model ────────────────────────────────────────────

def download_and_export(output_path: str = "models/deberta_onnx"):
    """
    Downloads ProtectAI/deberta-v3-base-prompt-injection-v2 which ships
    with a pre-built ONNX subfolder. No Torch export step needed.
    Run once during setup.
    """
    from pathlib import Path
    from huggingface_hub import snapshot_download

    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)

    model_id = "ProtectAI/deberta-v3-base-prompt-injection-v2"
    print(f"Downloading {model_id} to {out} ...")

    snapshot_download(
        repo_id=model_id,
        local_dir=str(out),
        ignore_patterns=["*.msgpack", "*.h5", "flax_model*", "tf_model*"],
    )

    print(f"\nModel ready at {out}")
    print("ONNX weights are in the 'onnx/' subfolder inside that directory.")
    print("Tier 2 classifier will load automatically on next service start.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Download and export model")
    parser.add_argument("--output", default="models/deberta_onnx")
    args = parser.parse_args()

    if args.download:
        download_and_export(args.output)