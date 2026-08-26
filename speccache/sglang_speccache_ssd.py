"""SSD-backed SpecCache evaluation runner.

Implements *SpecCache: Speculative KV Cache Reuse for Efficient RAG Serving*
(ACL 2026) on the SGLang blend runtime, alongside the paper's baselines, with a
CLI and result line that match QCFuse's ``blend/sglang_blend_ssd.py`` exactly.

Usage:
    python speccache/sglang_speccache_ssd.py --model qwen3-8b --dataset hotpotqa \
        --model_dir models --data_dir data --baseline speccache \
        --spec_model Llama-3.2-1B-Instruct
"""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Allow both `python speccache/sglang_speccache_ssd.py` and
# `python -m speccache.sglang_speccache_ssd`: running the file directly puts
# speccache/ on sys.path rather than the repository root, so the package's own
# absolute imports below would not resolve.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:  # keep the module importable (and testable) without a built SGLang
    from sglang.srt.utils.kv_ssd_manager import PACKED_KV_FORMAT
except ImportError:  # pragma: no cover - exercised only outside a real install
    PACKED_KV_FORMAT = "sgblend_kv_packed_v1"

from speccache.baselines import epic_indices, random_indices
from speccache.speccache_common import (
    BLEND_SEP,
    DEFAULT_DATA_DIR,
    SpecCacheEngineBase,
)
from speccache.speccache_config import (
    ALIGN_BUDGET,
    BUDGET_MODE,
    DEEP_LAYER_FRACTION,
    DEFAULT_RECOMPUTE_RATIO,
    DEFAULT_SPEC_MODEL,
    ENGINE_MEM_FRACTION_STATIC,
    EPIC_TOKENS_PER_CHUNK,
    EXTERNAL_INDEX_BASELINES,
    MAX_SPAN_LEN,
    REUSE_BASELINES,
    SPAN_BUDGET_SCALE,
    SUPPORTED_BASELINES,
    TAU_COVER,
    TAU_SMOOTH,
)
from speccache.spec_selector import (
    HiddenStateScorer,
    SpecCacheConfig,
    SpeculativeTokenSelector,
)
from speccache.token_align import segment_token_range, tokenize_segments
from speccache.utils import (
    build_prompt_for_dataset,
    evaluate_sample,
    get_max_new_tokens,
    get_metric_name,
    get_system_prompt,
    load_dataset,
)


def print_final_metrics(
    model_name: str,
    dataset_name: str,
    baseline: str,
    result: dict,
    metric_name: str,
) -> None:
    """Emit the single result line, in QCFuse's exact format."""
    if result["metric"]:
        score = sum(result["metric"]) / len(result["metric"])
        score_text = f"{score:.4f}"
        avg_ttft = sum(result["ttft"]) / len(result["ttft"])
        ttft_text = f"{avg_ttft:.4f}s"
    else:
        score_text = "nan"
        ttft_text = "nan"
    print(
        f"{model_name}\t{dataset_name}\t{baseline}\t"
        f"{metric_name}={score_text}\tavg_ttft={ttft_text}"
    )


def log(msg: str) -> None:
    """Diagnostics go to stderr so stdout stays a single parseable line."""
    print(msg, file=sys.stderr, flush=True)


@dataclass
class SpecSample:
    idx: int
    answers: List[str] = field(default_factory=list)
    prompt: str = ""
    plain_prompt: str = ""
    segments: List[str] = field(default_factory=list)
    doc_segment_range: Tuple[int, int] = (0, 0)
    sample_dir_chunk: str = ""
    sample_dir_query: str = ""
    has_cache: bool = False


class SpecCachePipelineEngine(SpecCacheEngineBase):
    """Two-phase runner: offline chunk-KV precompute, then online selective reuse."""

    def __init__(
        self,
        model_path: str,
        baseline: str = "speccache",
        cache_dir: str = "cache/speccache",
        spec_model_path: Optional[str] = None,
        spec_config: Optional[SpecCacheConfig] = None,
        epic_tokens: int = EPIC_TOKENS_PER_CHUNK,
        mem_fraction_static: float = ENGINE_MEM_FRACTION_STATIC,
        spec_device: str = "cuda",
        spec_attn: str = "auto",
        log_samples: bool = False,
        create_engine: bool = True,
    ):
        self.cache_dir = cache_dir
        self.spec_attn = spec_attn
        self.log_samples = log_samples
        self.spec_model_path = spec_model_path
        self.spec_config = spec_config or SpecCacheConfig()
        self.epic_tokens = int(epic_tokens)
        self.spec_device = spec_device

        self._spec_model = None
        self._spec_tokenizer = None
        self._scorer = None
        self._selector = None
        self._target_tokenizer = None

        # Load the speculative model BEFORE the engine.  On a shared GPU this
        # makes SGLang size its KV pool against the memory actually left
        # (rest_memory = available - total * (1 - mem_fraction_static)); on a
        # separate GPU it is simply harmless.  Ordering is safe either way
        # because SGLang starts its subprocesses with "spawn", so they do not
        # inherit this process's CUDA context.
        if baseline == "speccache":
            if not spec_model_path:
                raise ValueError("--spec_model is required for baseline=speccache")
            self._load_spec_model(spec_model_path)

        super().__init__(
            model_path,
            baseline=baseline,
            mem_fraction_static=mem_fraction_static,
            create_engine=create_engine,
        )

    # -- speculative model --------------------------------------------------

    def _load_spec_model(self, spec_model_path: str) -> None:
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        self._check_spec_device()
        log(
            f"[speccache] loading speculative model on {self.spec_device}: "
            f"{spec_model_path}"
        )
        cfg = AutoConfig.from_pretrained(spec_model_path, trust_remote_code=True)

        # Attention implementation dominates the scoring cost at ~8K tokens:
        # eager materializes an n^2 score matrix per layer per head. Try the
        # fastest available and report what actually loaded.
        if self.spec_attn == "auto":
            candidates = ["flash_attention_2", "sdpa", "eager"]
        else:
            candidates = [self.spec_attn]

        self._spec_model = None
        errors = []
        for impl in candidates:
            for kw in ("dtype", "torch_dtype"):
                try:
                    self._spec_model = AutoModelForCausalLM.from_pretrained(
                        spec_model_path,
                        trust_remote_code=True,
                        attn_implementation=impl,
                        **{kw: torch.bfloat16},
                    )
                    break
                except TypeError:
                    continue
                except Exception as exc:  # impl unavailable on this install
                    errors.append(f"{impl}: {type(exc).__name__}: {exc}")
                    break
            if self._spec_model is not None:
                log(f"[speccache] speculative attention implementation: {impl}")
                break
        if self._spec_model is None:
            raise RuntimeError(
                "could not load the speculative model with any attention "
                "implementation:\n  " + "\n  ".join(errors)
            )
        self._spec_model = self._spec_model.to(self.spec_device)
        self._spec_model.eval()
        self._spec_tokenizer = AutoTokenizer.from_pretrained(
            spec_model_path, trust_remote_code=True
        )
        num_layers = int(getattr(cfg, "num_hidden_layers", 0))
        if num_layers <= 0:
            raise ValueError(
                f"could not determine num_hidden_layers for {spec_model_path}"
            )
        self._scorer = HiddenStateScorer(
            self._spec_model,
            num_layers=num_layers,
            deep_layer_fraction=self.spec_config.deep_layer_fraction,
        )
        log(
            f"[speccache] speculative model has {num_layers} layers; "
            f"deep layers {self._scorer.deep_start}..{self._scorer.deep_end}"
        )

    def _check_spec_device(self) -> None:
        """Fail early and clearly if the requested speculative GPU is absent."""
        import torch

        device = str(self.spec_device)
        if not device.startswith("cuda"):
            return
        if not torch.cuda.is_available():
            raise RuntimeError(
                f"--spec_device {device} requested but CUDA is not available"
            )
        if ":" in device:
            index = int(device.split(":", 1)[1])
            count = torch.cuda.device_count()
            if index >= count:
                raise RuntimeError(
                    f"--spec_device {device} requested but only {count} CUDA "
                    f"device(s) are visible. Check CUDA_VISIBLE_DEVICES."
                )
            if index == 0:
                log(
                    "[speccache] NOTE: the speculative model shares cuda:0 with "
                    "the SGLang engine; pass --spec_device cuda:1 to separate them"
                )

    @property
    def target_tokenizer(self):
        if self._target_tokenizer is None:
            from transformers import AutoTokenizer

            self._target_tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, trust_remote_code=True
            )
        return self._target_tokenizer

    @property
    def selector(self) -> SpeculativeTokenSelector:
        if self._selector is None:
            self._selector = SpeculativeTokenSelector(
                self._scorer,
                self._spec_tokenizer,
                self.target_tokenizer,
                self.spec_config,
                device=self.spec_device,
            )
        return self._selector

    # -- cache paths --------------------------------------------------------

    def _cache_paths(self, dataset_name: str, sample_idx: int) -> Tuple[str, str]:
        base = Path(self.cache_dir)
        chunk_dir = base / "chunk_cache" / self.model_name / dataset_name
        query_dir = base / "query_cache" / self.model_name / dataset_name
        return (
            str(chunk_dir / f"sample_{sample_idx}"),
            str(query_dir / f"sample_{sample_idx}"),
        )

    @staticmethod
    def _read_chunk_meta(sample_dir: str) -> Optional[dict]:
        directory = Path(sample_dir)
        meta_path = directory / "kv_packed_meta.json"
        if not ((directory / "kv_packed.bin").exists() and meta_path.exists()):
            return None
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError):
            return None
        if meta.get("format") != PACKED_KV_FORMAT:
            return None
        return meta

    @classmethod
    def _has_chunk_cache(cls, sample_dir: str) -> bool:
        return cls._read_chunk_meta(sample_dir) is not None

    @staticmethod
    def _cached_token_count(meta: dict) -> Optional[int]:
        """Number of tokens stored per layer, from the packed-KV metadata."""
        layers = meta.get("layers") or {}
        entry = layers.get("0") or (layers.get(next(iter(layers), None)) if layers else None)
        if not entry:
            return None
        shape = (entry.get("k") or {}).get("shape")
        if not shape:
            return None
        return int(shape[0])

    # -- request arguments --------------------------------------------------

    def _ssd_args(self, sample: SpecSample) -> dict:
        return {
            "ssd_cache_path_chunk": sample.sample_dir_chunk,
            "ssd_cache_path_query": sample.sample_dir_query,
        }

    def _kvcompute_args(self) -> dict:
        """Offline pass: prefill every chunk independently and dump its KV.

        ``is_contextblend=False`` keeps this to a plain per-chunk KV dump -- no
        digest, no query cache -- which is exactly the "KV Cache Pool" the paper
        populates offline.
        """
        return {
            "blend_style": "KVCOMPUTE",
            "separator": BLEND_SEP,
            "start": 0,
            "ratio": 0.0,
            "method": "external",
            "is_contextblend": False,
        }

    def _blend_args(self, recompute_indices: Optional[List[int]]) -> dict:
        """Online pass: selective KV reuse with this baseline's token set."""
        args = {
            "blend_style": "DO_BLEND_FINISH",
            "separator": BLEND_SEP,
            "start": self.start,
            "method": self.method,
            "is_contextblend": False,
        }
        if self.baseline == "fullreuse":
            # ratio <= 0 makes the runtime recompute the query chunk only.
            args["ratio"] = 0.0
        elif self.baseline in EXTERNAL_INDEX_BASELINES:
            # The budget is decided client-side; ratio only has to stay > 0 so
            # the runtime does not fall into the query-only path.
            args["ratio"] = 1.0
            args["recompute_indices"] = list(recompute_indices or [])
        else:
            # cacheblend: the runtime picks the top-`ratio` deviating tokens.
            args["ratio"] = self.spec_config.recompute_ratio
        return args

    # -- sample preparation -------------------------------------------------

    def _prepare_sample(
        self,
        example: Dict,
        dataset_name: str,
        sample_idx: int,
        system_prompt: str,
    ) -> SpecSample:
        answers = example.get("answers", [])
        if isinstance(answers, str):
            answers = [answers]

        sample_dir_chunk, sample_dir_query = self._cache_paths(dataset_name, sample_idx)
        docs, q_prompt = build_prompt_for_dataset(example, dataset_name)
        segments, doc_range = self.build_segments(system_prompt, docs, q_prompt)
        prompt, _ = self._build_prompt(system_prompt, docs, q_prompt, use_sep=True)
        plain_prompt, _ = self._build_prompt(
            system_prompt, docs, q_prompt, use_sep=False
        )

        return SpecSample(
            idx=sample_idx,
            answers=answers,
            prompt=prompt,
            plain_prompt=plain_prompt,
            segments=segments,
            doc_segment_range=doc_range,
            sample_dir_chunk=sample_dir_chunk,
            sample_dir_query=sample_dir_query,
            has_cache=self._has_chunk_cache(sample_dir_chunk),
        )

    def _prepare_samples(
        self, dataset: List[Dict], dataset_name: str
    ) -> List[SpecSample]:
        system_prompt = get_system_prompt(dataset_name)
        return [
            self._prepare_sample(example, dataset_name, idx, system_prompt)
            for idx, example in enumerate(dataset)
        ]

    # -- token selection ----------------------------------------------------

    def select_indices(
        self, sample: SpecSample
    ) -> Tuple[Optional[List[int]], float, Dict[str, float]]:
        """Return ``(recompute_indices, selection_seconds, diagnostics)``.

        ``None`` means the runtime derives the selection itself (CacheBlend) or
        no selection is needed (full reuse / full recompute).
        """
        if self.baseline not in EXTERNAL_INDEX_BASELINES:
            return None, 0.0, {}

        start = time.perf_counter()
        if self.baseline == "random":
            spans = tokenize_segments(self.target_tokenizer, sample.segments)
            indices = random_indices(
                spans,
                sample.doc_segment_range,
                self.spec_config.recompute_ratio,
                seed=sample.idx,
            )
            elapsed = time.perf_counter() - start
            lo, hi = segment_token_range(spans, sample.doc_segment_range)
            return (
                indices,
                elapsed,
                {
                    "realized_ratio": len(indices) / max(1, hi - lo),
                    "tokenize_time": elapsed,
                    "score_time": 0.0,
                    "align_time": 0.0,
                    "selected": len(indices),
                },
            )

        if self.baseline == "epic":
            # EPIC needs no model and no alignment: its whole cost is finding
            # the chunk boundaries, i.e. tokenizing the prompt.
            spans = tokenize_segments(self.target_tokenizer, sample.segments)
            tokenize_time = time.perf_counter() - start
            indices = epic_indices(
                spans, sample.doc_segment_range, self.epic_tokens
            )
            elapsed = time.perf_counter() - start
            lo, hi = segment_token_range(spans, sample.doc_segment_range)
            region = max(1, hi - lo)
            return (
                indices,
                elapsed,
                {
                    "realized_ratio": len(indices) / region,
                    "tokenize_time": tokenize_time,
                    "score_time": 0.0,
                    "align_time": 0.0,
                    "selected": len(indices),
                },
            )

        result = self.selector.select(sample.segments, sample.doc_segment_range)
        elapsed = time.perf_counter() - start
        return (
            result.target_indices,
            elapsed,
            {
                "realized_ratio": result.realized_ratio,
                "score_time": result.score_time,
                "align_time": result.align_time,
                "span_time": result.span_time,
                "tokenize_time": result.tokenize_time,
                "selected": len(result.target_indices),
                "top_target_indices": result.top_target_indices,
            },
        )

    # -- phases -------------------------------------------------------------

    def _drain_generate(self, prompt: str, params: dict, **kwargs):
        for _ in self.llm.generate(prompt, params, stream=True, **kwargs):
            pass

    def phase1_offline(self, dataset: List[Dict], dataset_name: str) -> int:
        """Precompute and persist each chunk's KV cache. Skips existing caches."""
        if self.baseline not in REUSE_BASELINES:
            return 0

        system_prompt = get_system_prompt(dataset_name)
        built = 0
        for idx, example in enumerate(dataset):
            sample_dir_chunk, _ = self._cache_paths(dataset_name, idx)
            if self._has_chunk_cache(sample_dir_chunk):
                continue

            sample = self._prepare_sample(example, dataset_name, idx, system_prompt)
            self._drain_generate(
                sample.prompt,
                {"temperature": 0, "max_new_tokens": 1},
                **self._kvcompute_args(),
                **self._ssd_args(sample),
            )
            if not self._has_chunk_cache(sample_dir_chunk):
                raise RuntimeError(
                    f"sample_{idx} SSD cache was not generated: {sample_dir_chunk}"
                )
            built += 1
            if built % 20 == 0:
                log(f"[speccache] offline precompute: {built} samples written")
        return built

    def verify_setup(self, dataset: List[Dict], dataset_name: str) -> None:
        """Validate the cache before anything else touches the blend path.

        warmup_blend runs real blend requests, so a stale cache would surface
        there as an opaque IndexError from deep inside the runtime.  Checking
        first means the actionable message is the one the user sees.
        """
        if self.baseline not in REUSE_BASELINES:
            return
        system_prompt = get_system_prompt(dataset_name)
        for idx, example in enumerate(dataset):
            sample = self._prepare_sample(example, dataset_name, idx, system_prompt)
            if sample.has_cache:
                self.verify_cache_length(sample)
                return
        log("[speccache] WARNING: no sample has a KV cache; nothing will be scored")

    def warmup_blend(
        self,
        dataset: List[Dict],
        dataset_name: str,
        num_warmup: int = 3,
    ) -> None:
        """Run the last few samples through the real path to warm the kernels."""
        if not dataset:
            return

        sample_data = self._prepare_samples(dataset, dataset_name)
        is_fullcomp = self.baseline == "fullcomp"
        start_idx = max(0, len(sample_data) - num_warmup)

        for sample in sample_data[start_idx:]:
            if is_fullcomp:
                self._drain_generate(
                    sample.plain_prompt, {"temperature": 0, "max_new_tokens": 1}
                )
                continue
            if not sample.has_cache:
                continue
            indices, _, _ = self.select_indices(sample)
            self._drain_generate(
                sample.prompt,
                {"temperature": 0, "max_new_tokens": 1},
                **self._blend_args(indices),
                **self._ssd_args(sample),
            )

    def phase2_online(self, dataset: List[Dict], dataset_name: str) -> dict:
        result_bucket: Dict[str, list] = {"ttft": [], "metric": []}
        diagnostics: Dict[str, list] = {
            "select_time": [],
            "score_time": [],
            "align_time": [],
            "tokenize_time": [],
            "realized_ratio": [],
        }

        is_fullcomp = self.baseline == "fullcomp"
        sample_data = self._prepare_samples(dataset, dataset_name)
        params = {"temperature": 0, "max_new_tokens": get_max_new_tokens(dataset_name)}
        # Verified once, on the first blended sample: our client-side token
        # index space must be the runtime's, or the selection is meaningless.
        needs_alignment_check = self.baseline in EXTERNAL_INDEX_BASELINES

        for sample in sample_data:
            if is_fullcomp:
                result = self._timed_generate(sample.plain_prompt, params)
                self._append_result(result_bucket, result, sample, dataset_name)
                continue

            if not sample.has_cache:
                continue

            indices, select_time, stats = self.select_indices(sample)

            result = self._timed_generate(
                sample.prompt,
                params,
                **self._blend_args(indices),
                **self._ssd_args(sample),
            )
            # Selection runs before the target prefill and is on the critical
            # path here, so it is charged to TTFT -- the same accounting QCFuse
            # applies to its QCOMPUTE pass.
            result["ttft"] += select_time

            if needs_alignment_check:
                self.verify_token_alignment(sample, result.get("prompt_tokens"))
                needs_alignment_check = False

            self._append_result(
                result_bucket,
                result,
                sample,
                dataset_name,
                extra={
                    "select_seconds": select_time,
                    "tokenize_seconds": stats.get("tokenize_time", 0.0),
                    "score_seconds": stats.get("score_time", 0.0),
                    "align_seconds": stats.get("align_time", 0.0),
                    "realized_ratio": stats.get("realized_ratio"),
                    "num_recompute_tokens": (
                        len(indices) if indices is not None else None
                    ),
                    "prompt_tokens": result.get("prompt_tokens"),
                },
            )
            diagnostics["select_time"].append(select_time)
            diagnostics["score_time"].append(stats.get("score_time", 0.0))
            diagnostics["align_time"].append(stats.get("align_time", 0.0))
            diagnostics["tokenize_time"].append(stats.get("tokenize_time", 0.0))
            if "realized_ratio" in stats:
                diagnostics["realized_ratio"].append(stats["realized_ratio"])

        result_bucket["diagnostics"] = diagnostics
        return result_bucket

    def verify_cache_length(self, sample: SpecSample) -> None:
        """Assert the cached KV covers exactly this prompt's tokens.

        The cache is keyed only by (model, dataset, sample index), so a cache
        built from a different tokenizer, chat template, prompt layout or
        dataset would be silently reused.  A cache SHORTER than the prompt
        raises an IndexError deep in the blend path; a cache LONGER than it
        fails silently -- the reused KV no longer lines up with the token
        positions the runtime computed, and the run produces plausible but
        wrong answers.  Checking the packed metadata catches both up front.
        """
        meta = self._read_chunk_meta(sample.sample_dir_chunk)
        if meta is None:
            return
        cached = self._cached_token_count(meta)
        if cached is None:
            log("[speccache] WARNING: packed KV metadata carries no shape; "
                "cache length could not be verified")
            return
        expected = len(tokenize_segments(self.target_tokenizer, sample.segments))
        if cached != expected:
            raise RuntimeError(
                f"KV cache length mismatch for {sample.sample_dir_chunk}: cache "
                f"holds {cached} tokens, this prompt tokenizes to {expected}. "
                "The cache was built from a different prompt, tokenizer or "
                "dataset. Delete --cache_dir and rebuild it."
            )
        log(f"[speccache] KV cache length verified: {cached} tokens")

    def verify_token_alignment(self, sample: SpecSample, prompt_tokens) -> None:
        """Assert that our token index space is the runtime's token index space.

        ``recompute_indices`` are positions into the runtime's separator-stripped
        token sequence.  We derive them client-side by reproducing
        ``CacheBlender.split_text_tokens``; if the two tokenizations ever
        diverge, the runtime would recompute the *wrong* tokens and still return
        a plausible answer.  Comparing against the prompt length the runtime
        reports turns that silent corruption into a hard failure.
        """
        if prompt_tokens is None:
            log(
                "[speccache] WARNING: the runtime did not report prompt_tokens; "
                "token alignment could not be verified"
            )
            return
        expected = len(tokenize_segments(self.target_tokenizer, sample.segments))
        if int(prompt_tokens) != expected:
            raise RuntimeError(
                "token index space mismatch between the runner and the runtime: "
                f"runtime prefilled {int(prompt_tokens)} tokens, the runner "
                f"tokenized {expected}. recompute_indices would address the wrong "
                "tokens. Check that the runner and the engine load the same "
                f"tokenizer from {self.model_path}."
            )
        log(f"[speccache] token alignment verified: {expected} prompt tokens")

    def _append_result(
        self,
        bucket: dict,
        result: dict,
        sample: SpecSample,
        dataset_name: str,
        extra: Optional[dict] = None,
    ) -> float:
        score = evaluate_sample(result["text"], sample.answers, dataset_name)
        bucket["ttft"].append(result["ttft"])
        bucket["metric"].append(score)
        if self.log_samples:
            self._emit_sample_record(sample, dataset_name, score, result, extra)
        return score

    def _emit_sample_record(
        self,
        sample: SpecSample,
        dataset_name: str,
        score: float,
        result: dict,
        extra: Optional[dict] = None,
    ) -> None:
        """One JSON line per sample, for offline analysis.

        The leading nine fields match QCFuse's per-sample logging exactly, so a
        script that parses one system's output parses the other's unchanged.
        SpecCache-specific fields are appended after them.
        """
        record = {
            "sample_idx": sample.idx,
            "model": self.model_name,
            "dataset": dataset_name,
            "baseline": self.baseline,
            "metric": get_metric_name(dataset_name),
            "score": score,
            "ttft_seconds": result["ttft"],
            "prediction": result["text"],
            "answers": sample.answers,
        }
        if extra:
            record.update(extra)
        print(
            "SAMPLE_RESULT\t" + json.dumps(record, ensure_ascii=False),
            flush=True,
        )

    def shutdown(self):
        if self._scorer is not None:
            self._scorer.close()
            self._scorer = None
        super().shutdown()


def report_diagnostics(result: dict, num_samples: int) -> None:
    diagnostics = result.get("diagnostics") or {}
    scored = len(result["metric"])
    log(f"[speccache] scored {scored}/{num_samples} samples")

    def mean(values):
        return sum(values) / len(values) if values else float("nan")

    if diagnostics.get("select_time"):
        log(
            "[speccache] selection overhead per sample: "
            f"total={mean(diagnostics['select_time'])*1000:.1f}ms "
            f"(tokenize={mean(diagnostics['tokenize_time'])*1000:.1f}ms, "
            f"score={mean(diagnostics['score_time'])*1000:.1f}ms, "
            f"align={mean(diagnostics['align_time'])*1000:.1f}ms)"
        )
    if diagnostics.get("realized_ratio"):
        ratios = diagnostics["realized_ratio"]
        log(
            "[speccache] realized recompute ratio over the document region: "
            f"mean={mean(ratios):.4f} min={min(ratios):.4f} max={max(ratios):.4f}"
        )


def run_dry(engine, dataset: List[Dict], dataset_name: str) -> None:
    """Validate everything up to the target prefill, without the target model.

    Loads only the tokenizers and the speculative model, then for each sample
    assembles the prompt, tokenizes it the way the runtime will, and runs the
    selection.  This catches the things that actually go wrong first -- bad
    model paths, prompt layout, chunk boundaries, tokenizer drift, an empty or
    oversized selection -- in seconds instead of after a multi-minute load of
    the target model.
    """
    system_prompt = get_system_prompt(dataset_name)
    log("")
    log(f"=== DRY RUN: {dataset_name}, {len(dataset)} sample(s), "
        f"baseline={engine.baseline} ===")

    for idx, example in enumerate(dataset):
        sample = engine._prepare_sample(example, dataset_name, idx, system_prompt)
        target_spans = tokenize_segments(engine.target_tokenizer, sample.segments)
        doc_lo, doc_hi = segment_token_range(target_spans, sample.doc_segment_range)

        log("")
        log(f"--- sample {idx} ---")
        log(f"  chunks           : {len(sample.segments)} "
            f"(1 system + {len(sample.segments) - 2} docs + 1 query)")
        log(f"  target tokens    : {len(target_spans)}")
        log(f"  document region  : [{doc_lo}, {doc_hi})  = {doc_hi - doc_lo} tokens")
        if len(target_spans) > engine.context_length:
            log(f"  !! prompt exceeds context_length={engine.context_length}; "
                "the runtime will reject or truncate it")

        indices, select_time, stats = engine.select_indices(sample)

        # The first forward pays CUDA autotuning, allocator growth and kernel
        # JIT. Repeat it so warmup cost is not mistaken for scoring cost --
        # only the steady-state number is what TTFT would actually carry.
        repeats = []
        if indices is not None and engine.baseline == "speccache":
            for _ in range(2):
                _, again, again_stats = engine.select_indices(sample)
                repeats.append((again, again_stats.get("score_time", 0.0)))

        if indices is None:
            log("  selection        : decided inside the runtime "
                f"(method={engine.method}); nothing to check here")
            continue

        if engine.baseline == "speccache":
            spec_spans = tokenize_segments(engine._spec_tokenizer, sample.segments)
            ratio = len(spec_spans) / max(1, len(target_spans))
            log(f"  spec tokens      : {len(spec_spans)}  "
                f"({ratio:.2f}x the target count)")
            if not 0.8 <= ratio <= 1.25:
                log("  !! the two tokenizers differ a lot in granularity; the "
                    "realized ratio will drift from --ratio unless you pass "
                    "--align_budget target")

        log(f"  selected         : {len(indices)} tokens")
        log(f"  realized ratio   : {stats.get('realized_ratio', float('nan')):.4f} "
            f"(asked for {engine.spec_config.recompute_ratio})")
        log(f"  selection time   : {select_time * 1000:.1f}ms "
            f"(tokenize={stats.get('tokenize_time', 0) * 1000:.1f} "
            f"score={stats.get('score_time', 0) * 1000:.1f} "
            f"span={stats.get('span_time', 0) * 1000:.1f} "
            f"align={stats.get('align_time', 0) * 1000:.1f})  [first call]")
        if repeats:
            best_total = min(r[0] for r in repeats)
            best_score = min(r[1] for r in repeats)
            log(f"  after warmup     : {best_total * 1000:.1f}ms "
                f"(score={best_score * 1000:.1f}ms)  <- the number that matters")
            if select_time > 1.5 * best_total:
                log(f"  note: {(select_time - best_total) * 1000:.0f}ms of the "
                    "first call was one-time warmup, not per-request cost")

        if not indices:
            log("  !! selected nothing -- this degenerates to full reuse")
        else:
            if not all(doc_lo <= i < doc_hi for i in indices):
                raise RuntimeError(
                    "selection escaped the document region; the runtime would "
                    "silently drop those indices"
                )
            top = stats.get("top_target_indices") or []
            if top:
                log("  highest-scoring  : "
                    + repr([
                        engine.target_tokenizer.decode([target_spans[i].token_id])
                        for i in top[:20]
                    ]))
            log("  first in prompt  : "
                + repr([
                    engine.target_tokenizer.decode([target_spans[i].token_id])
                    for i in indices[:12]
                ]))

    log("")
    log("=== DRY RUN OK: prompts, tokenization and selection all check out ===")
    log("Re-run without --dry_run to build the KV cache and evaluate.")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="SSD-backed SpecCache runner")
    # --- QCFuse-compatible arguments ---
    parser.add_argument("--data_dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument(
        "--baseline",
        default="speccache",
        choices=SUPPORTED_BASELINES,
        help="fullcomp, fullreuse, cacheblend, epic, or speccache",
    )
    parser.add_argument("--size", type=int, default=200)
    parser.add_argument("--dataset", type=str, default="hotpotqa", help="Dataset name")
    parser.add_argument(
        "--model",
        type=str,
        default="qwen3-8b",
        help="Model name under --model_dir, or a full model path",
    )
    parser.add_argument(
        "--model_dir", type=str, default="", help="Base model directory"
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default="cache/speccache",
        help="Base SSD directory for KV cache storage",
    )

    # --- SpecCache-specific arguments ---
    parser.add_argument(
        "--spec_model",
        type=str,
        default=DEFAULT_SPEC_MODEL,
        help="Speculative model name under --model_dir, or a full path",
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=DEFAULT_RECOMPUTE_RATIO,
        help="Global recomputation ratio rho (SpecCache and CacheBlend)",
    )
    parser.add_argument(
        "--deep_layer_fraction",
        type=float,
        default=DEEP_LAYER_FRACTION,
        help="Fraction of trailing speculative-model layers to aggregate (Eq. 1)",
    )
    parser.add_argument(
        "--tau_smooth", type=float, default=TAU_SMOOTH, help="Span segmentation (Eq. 4)"
    )
    parser.add_argument(
        "--tau_cover", type=float, default=TAU_COVER, help="Span completion (Eq. 5)"
    )
    parser.add_argument("--max_span_len", type=int, default=MAX_SPAN_LEN)
    parser.add_argument(
        "--no_span",
        action="store_true",
        help="Disable Semantic Span Completion (Table 1 ablation)",
    )
    parser.add_argument(
        "--budget_mode",
        choices=("expand", "fixed"),
        default=BUDGET_MODE,
        help="expand: span completion may grow the set to scale*rho (paper-literal); "
        "fixed: hold the realized ratio at rho",
    )
    parser.add_argument("--span_budget_scale", type=float, default=SPAN_BUDGET_SCALE)
    parser.add_argument(
        "--align_budget",
        choices=("spec", "target"),
        default=ALIGN_BUDGET,
        help="Where the recompute budget is enforced. 'spec' (paper-literal) sizes "
        "it in the speculative token space; with a mismatched tokenizer the "
        "realized target ratio drifts above rho. 'target' holds the realized "
        "ratio at rho for iso-budget comparison against CacheBlend/EPIC.",
    )
    parser.add_argument(
        "--epic_tokens",
        type=int,
        default=EPIC_TOKENS_PER_CHUNK,
        help="Tokens recomputed per chunk for --baseline epic",
    )
    parser.add_argument(
        "--mem_fraction_static",
        type=float,
        default=ENGINE_MEM_FRACTION_STATIC,
        help="SGLang static memory fraction; lower it if the speculative model OOMs",
    )
    parser.add_argument(
        "--spec_device",
        type=str,
        default="cuda",
        help="GPU for the speculative model, e.g. cuda:1. The SGLang engine "
        "always takes cuda:0, so a second device removes all memory and SM "
        "contention between the two models.",
    )
    parser.add_argument(
        "--start",
        type=int,
        default=None,
        help="Override the selection layer. Layers below it run a full "
        "cross-chunk prefill, so this is a confound when comparing methods: "
        "cacheblend needs start=1 to have a recomputed layer to measure "
        "deviation against, while the external-index baselines default to 0. "
        "Set it explicitly to compare like with like.",
    )
    parser.add_argument(
        "--invert_score",
        action="store_true",
        help="Rank by ascending hidden-state norm instead of descending "
        "(diagnostic: tests whether the norm correlates with KV deviation in "
        "the opposite direction).",
    )
    parser.add_argument(
        "--spec_attn",
        choices=("auto", "flash_attention_2", "sdpa", "eager"),
        default="auto",
        help="Attention implementation for the speculative model. 'auto' tries "
        "flash_attention_2, then sdpa, then eager. eager is O(n^2) in memory "
        "and very slow on ~8K-token prompts.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Assemble prompts, tokenize and run selection without loading the "
        "target model or touching the KV cache. Fast sanity check.",
    )
    parser.add_argument(
        "--log_samples",
        action="store_true",
        help="Emit one 'SAMPLE_RESULT\\t{json}' line per sample on stdout, in "
        "QCFuse's per-sample logging format.",
    )
    parser.add_argument(
        "--offline_only",
        action="store_true",
        help="Build the KV cache pool and exit without evaluating",
    )
    return parser


def main():
    args = build_arg_parser().parse_args()

    data_dir = Path(args.data_dir)
    model_arg = Path(args.model)
    model_path = str(
        model_arg if model_arg.is_absolute() else Path(args.model_dir) / args.model
    )
    model_name = Path(model_path).name
    dataset_name = args.dataset
    dataset_path = data_dir / f"{dataset_name}.jsonl"
    if not dataset_path.exists():
        raise FileNotFoundError(dataset_path)

    spec_model_path = None
    if args.baseline == "speccache":
        spec_arg = Path(args.spec_model)
        spec_model_path = str(
            spec_arg if spec_arg.is_absolute() else Path(args.model_dir) / args.spec_model
        )

    origin_dataset = load_dataset(str(dataset_path))
    dataset = origin_dataset[: min(args.size, len(origin_dataset))]
    metric_name = get_metric_name(dataset_name)

    spec_config = SpecCacheConfig(
        deep_layer_fraction=args.deep_layer_fraction,
        recompute_ratio=args.ratio,
        enable_span=not args.no_span,
        tau_smooth=args.tau_smooth,
        tau_cover=args.tau_cover,
        max_span_len=args.max_span_len,
        budget_mode=args.budget_mode,
        span_budget_scale=args.span_budget_scale,
        align_budget=args.align_budget,
        invert_score=args.invert_score,
    )

    with SpecCachePipelineEngine(
        model_path,
        baseline=args.baseline,
        cache_dir=args.cache_dir,
        spec_model_path=spec_model_path,
        spec_config=spec_config,
        epic_tokens=args.epic_tokens,
        mem_fraction_static=args.mem_fraction_static,
        spec_device=args.spec_device,
        spec_attn=args.spec_attn,
        log_samples=args.log_samples,
        create_engine=not args.dry_run,
    ) as engine:
        if args.start is not None:
            engine.start = int(args.start)
            log(f"[speccache] selection layer overridden to start={engine.start}")
        if args.dry_run:
            run_dry(engine, dataset, dataset_name)
            return

        engine.warmup(num_warmup=3)

        built = engine.phase1_offline(dataset, dataset_name)
        if built:
            log(f"[speccache] offline precompute wrote {built} sample caches")
        if args.offline_only:
            log("[speccache] --offline_only set; skipping evaluation")
            return

        engine.verify_setup(dataset, dataset_name)
        engine.warmup_blend(dataset, dataset_name)
        result = engine.phase2_online(dataset, dataset_name)

        report_diagnostics(result, len(dataset))
        print_final_metrics(
            model_name, dataset_name, args.baseline, result, metric_name
        )


if __name__ == "__main__":
    main()
