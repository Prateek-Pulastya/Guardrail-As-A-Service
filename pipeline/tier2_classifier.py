"""
Tier 2: Lightweight ML classifier for semantic injection detection.
Uses ProtectAI/deberta-v3-small-prompt-injection — 141M params, ONNX native.
Target: < 20ms inference on CPU with LRU caching for repeated prompts.

Model download (run once):
    python -m pipeline.tier2_classifier --download
"""

import argparse
import hashlib
import logging
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class Tier2Result:
    blocked: bool
    score: float        # injection probability 0.0 – 1.0
    latency_ms: float = 0.0
    reason: Optional[str] = None
    cache_hit: bool = False


class Tier2Classifier:
    def __init__(self, config: dict):
        cfg = config.get("tier2", {})
        self.threshold: float = cfg.get("threshold", 0.75)
        self.max_tokens: int  = cfg.get("max_tokens", 128)   # reduced from 256 — faster
        cache_size: int       = cfg.get("cache_size", 10000)
        model_path = Path(cfg.get("model_path", "models/deberta_onnx"))

        self._pipeline   = None
        self._available  = False

        # Build a bound cached inference method with configurable maxsize
        self._cached_infer = lru_cache(maxsize=cache_size)(self._raw_infer)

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
            import onnxruntime as ort
            from optimum.onnxruntime import ORTModelForSequenceClassification
            from transformers import AutoTokenizer, pipeline as hf_pipeline

            # Tune ONNX session for low-latency CPU inference
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

            tokenizer = AutoTokenizer.from_pretrained(
                str(model_path), use_fast=True   # fast tokenizer = lower overhead
            )
            tokenizer.model_input_names = ["input_ids", "attention_mask"]

            onnx_path = model_path / "onnx"
            load_kwargs = dict(
                session_options=opts,
                providers=["CPUExecutionProvider"],
            )
            if onnx_path.exists():
                ort_model = ORTModelForSequenceClassification.from_pretrained(
                    str(model_path), export=False, subfolder="onnx", **load_kwargs
                )
            else:
                # Fall back: export on the fly (slower startup, one-time cost)
                ort_model = ORTModelForSequenceClassification.from_pretrained(
                    str(model_path), export=True, **load_kwargs
                )

            self._pipeline = hf_pipeline(
                task="text-classification",
                model=ort_model,
                tokenizer=tokenizer,
                truncation=True,
                max_length=self.max_tokens,
            )

            # Warm up — first inference is always slow due to graph compilation
            logger.info("Warming up Tier 2 model...")
            for _ in range(3):
                self._pipeline("warm up prompt")
            logger.info("Tier 2 warm-up complete.")

            self._available = True
            logger.info("Tier 2 classifier loaded from %s", model_path)

        except Exception as e:
            logger.error("Failed to load Tier 2 model: %s — Tier 2 will be skipped", e)

    def validate(self, text: str) -> Tier2Result:
        start = time.perf_counter()

        if not self._available:
            return Tier2Result(blocked=False, score=0.0, latency_ms=_elapsed_ms(start))

        # Hash the text for cache key — avoids storing raw text in memory
        text_hash = hashlib.sha256(text.encode()).hexdigest()

        try:
            # Check cache first
            cache_info_before = self._cached_infer.cache_info()
            injection_score = self._cached_infer(text_hash, text)
            cache_info_after = self._cached_infer.cache_info()
            was_cached = cache_info_after.hits > cache_info_before.hits

            blocked = injection_score >= self.threshold
            return Tier2Result(
                blocked=blocked,
                score=injection_score,
                latency_ms=_elapsed_ms(start),
                cache_hit=was_cached,
                reason="ML classifier flagged input as likely prompt injection"
                if blocked else None,
            )

        except Exception as e:
            logger.error("Tier 2 inference error: %s", e)
            return Tier2Result(blocked=False, score=0.0, latency_ms=_elapsed_ms(start))

    def _raw_infer(self, text_hash: str, text: str) -> float:
        """Raw inference — only called on cache miss."""
        result = self._pipeline(text)[0]
        label  = result["label"].upper()
        score  = float(result["score"])
        # fmops/distilbert-prompt-injection labels: LABEL_0=benign, LABEL_1=injection
        # ProtectAI labels: SAFE / INJECTION
        # Handle all known label conventions
        injection_labels = {"INJECTION", "MALICIOUS", "LABEL_1", "1"}
        return score if label in injection_labels else 1.0 - score

    def cache_info(self) -> dict:
        info = self._cached_infer.cache_info()
        return {
            "hits":    info.hits,
            "misses":  info.misses,
            "maxsize": info.maxsize,
            "currsize": info.currsize,
            "hit_rate": round(info.hits / max(info.hits + info.misses, 1) * 100, 1),
        }


def _elapsed_ms(start: float) -> float:
    return (time.perf_counter() - start) * 1000


# ── CLI: download model ───────────────────────────────────────────────────────

def download_and_export(output_path: str = "models/deberta_onnx"):
    """
    Downloads codeintegrity-ai/promptguard.
    Smaller model (141M vs 334M params) — faster inference, same accuracy.
    Ships with pre-built ONNX weights. No Torch export needed.
    Run once during setup.
    """
    from huggingface_hub import snapshot_download

    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)

    # Small model — 141M params, native ONNX, ~20ms on CPU
    # fmops/distilbert-prompt-injection — fully public, no auth, no gating
    # 66M params, DistilBERT — fastest available public option
    model_id = "fmops/distilbert-prompt-injection"
    print(f"Downloading {model_id} to {out} ...")
    print("Fully public model — no HuggingFace login required.\n")

    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_id)

    tokenizer.save_pretrained(str(out))
    model.save_pretrained(str(out))

    print("\nExporting to ONNX...")
    from optimum.exporters.onnx import main_export
    main_export(
        model_name_or_path=str(out),
        output=str(out / "onnx"),
        task="text-classification",
        opset=14,
    )

    print(f"\nModel ready at {out}/onnx/")
    print("Run `uvicorn api.main:app` to start — model loads and warms up automatically.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true", help="Download model")
    parser.add_argument("--output", default="models/deberta_onnx")
    args = parser.parse_args()

    if args.download:
        download_and_export(args.output)