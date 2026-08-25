"""Shared constants, prompt assembly, and the engine base for SpecCache.

Prompt assembly, chat templates, the ``BLEND_SEP`` delimiter, engine
construction and TTFT measurement are all kept byte-for-byte compatible with
QCFuse's ``blend/blend_common.py`` so the two systems can be compared directly.
"""

import time
from pathlib import Path
from typing import List, Optional, Tuple

from speccache.speccache_config import (
    BASELINE_CONFIG,
    ENGINE_CONTEXT_LENGTH,
    ENGINE_MAX_TOTAL_TOKENS,
    ENGINE_MEM_FRACTION_STATIC,
    SUPPORTED_BASELINES,
)

DEFAULT_DATA_DIR = Path(__file__).parent.parent / "data"

# Frontend-only delimiter. The tokenizer path splits on this string before
# tokenization, so it must not rely on whitespace to avoid token merges.
BLEND_SEP = "<|blendsep|>"

# Model template configurations (identical to QCFuse).
TEMPLATES = {
    "llama": (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n",
        "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n",
        "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
    ),
    "mistral": ("<s>[INST]", "", "[/INST]"),
    "qwen": (
        "<|im_start|>system\n",
        "<|im_end|>\n<|im_start|>user\n",
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    ),
}


class SpecCacheEngineBase:
    """Base class with shared engine functionality.

    Mirrors ``QCFuse.blend.blend_common.BlendEngineBase``: same engine flags,
    same prompt assembly, same TTFT definition.
    """

    def __init__(
        self,
        model_path: str,
        baseline: str = "speccache",
        mem_fraction_static: float = ENGINE_MEM_FRACTION_STATIC,
        engine: Optional[object] = None,
        create_engine: bool = True,
    ):
        self.model_name = Path(model_path).name.lower()
        self.model_path = model_path
        self.context_length = ENGINE_CONTEXT_LENGTH
        self._model_config = None

        if engine is not None:
            self.llm = engine
        elif not create_engine:
            # --dry_run: everything up to the target prefill, without paying
            # for a multi-minute model load.
            self.llm = None
        else:
            # Imported lazily so prompt assembly and token selection stay
            # importable (and unit-testable) without a built SGLang.
            import sglang as sgl

            self.llm = sgl.Engine(
                model_path=model_path,
                mem_fraction_static=mem_fraction_static,
                max_total_tokens=ENGINE_MAX_TOTAL_TOKENS,
                context_length=self.context_length,
                tp_size=1,
                disable_cuda_graph=True,
                trust_remote_code=True,
                disable_radix_cache=True,
                chunked_prefill_size=-1,
                dtype="bfloat16",
                attention_backend="triton",
            )

        self.set_baseline(baseline)

    def set_baseline(self, baseline: str):
        """Switch baseline configuration."""
        if baseline not in SUPPORTED_BASELINES:
            raise ValueError(
                f"Unsupported baseline={baseline!r}; expected one of "
                f"{SUPPORTED_BASELINES}"
            )
        self.baseline = baseline
        self.first_style, self.start, self.method = BASELINE_CONFIG[baseline]

    def _get_model_config(self) -> dict:
        """Get model architecture parameters (cached)."""
        if self._model_config is not None:
            return self._model_config

        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(self.model_path, trust_remote_code=True)
        head_dim = getattr(config, "head_dim", None)
        if head_dim is None:
            head_dim = config.hidden_size // config.num_attention_heads
        if getattr(config, "multi_query_attention", False):
            num_kv_heads = getattr(config, "multi_query_group_num", 1)
        else:
            num_kv_heads = getattr(
                config,
                "num_key_value_heads",
                getattr(
                    config,
                    "multi_query_group_num",
                    config.num_attention_heads,
                ),
            )

        self._model_config = {
            "head_dim": head_dim,
            "num_layers": getattr(config, "num_hidden_layers", 32),
            "num_heads": getattr(config, "num_attention_heads", 32),
            "num_kv_heads": num_kv_heads,
        }
        return self._model_config

    def _get_template(self) -> Tuple[str, str, str]:
        """Get model template based on model name."""
        for prefix, template in TEMPLATES.items():
            if self.model_name.startswith(prefix):
                return template
        return ("", "", "")

    def build_segments(
        self, system_prompt: str, docs: List[str], q_prompt: List[str]
    ) -> Tuple[List[str], Tuple[int, int]]:
        """Return the prompt segments and the document segment range.

        The segment list is exactly what the runtime sees after splitting on
        ``BLEND_SEP``, so token indices computed over it address the same
        positions the blend path will index.
        """
        sys_h, sys_e, asst_h = self._get_template()
        prefix = sys_h + system_prompt + sys_e
        suffix = "".join(q_prompt) + "\n\n## Answer\n" + asst_h
        segments = [prefix] + list(docs) + [suffix]
        return segments, (1, 1 + len(docs))

    def _build_prompt(
        self, system_prompt: str, docs: List[str], q_prompt: List[str], use_sep: bool
    ) -> Tuple[str, str]:
        """Build complete prompt from components."""
        segments, _ = self.build_segments(system_prompt, docs, q_prompt)
        if use_sep:
            query_sep = BLEND_SEP.join(q_prompt)
            return BLEND_SEP.join(segments), query_sep
        return "".join(segments), segments[-1]

    def _timed_generate(self, prompt: str, params: dict, **kwargs) -> dict:
        """Run streaming generate and return generated text plus TTFT.

        TTFT is defined exactly as in QCFuse: wall time from just before the
        call to the first streamed chunk carrying non-empty text.
        """
        start = time.time()
        ttft, text = None, ""
        prompt_tokens = None
        for out in self.llm.generate(prompt, params, stream=True, **kwargs):
            if ttft is None and out.get("text"):
                ttft = time.time() - start
            text = out.get("text", "")
            if prompt_tokens is None:
                prompt_tokens = (out.get("meta_info") or {}).get("prompt_tokens")
        ttft = ttft or (time.time() - start)
        return {"text": text, "ttft": ttft, "prompt_tokens": prompt_tokens}

    def warmup(self, num_warmup: int = 3):
        from sglang.srt.utils.triton_attention_score import warmup_triton_kernels

        cfg = self._get_model_config()
        warmup_triton_kernels(
            head_dims=[cfg["head_dim"]],
            num_warmup_iters=3,
            num_layers=cfg["num_layers"],
            num_heads=cfg["num_heads"],
            num_kv_heads=cfg["num_kv_heads"],
        )

        sys_h, sys_e, asst_h = self._get_template()
        warmup_prompt = (
            sys_h + "You are a helpful assistant." + sys_e
            + "Hello, how are you?" + asst_h
        )
        for _ in range(num_warmup):
            for _ in self.llm.generate(
                warmup_prompt,
                {"temperature": 0, "max_new_tokens": 1},
                stream=True,
                blend_style=None,
            ):
                pass

    def shutdown(self):
        if hasattr(self, "llm") and self.llm is not None:
            self.llm.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.shutdown()
        return False
