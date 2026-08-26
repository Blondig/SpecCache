"""Speculative token selection: the core of SpecCache (ACL 2026, Sec. 2.2-2.4).

Given the assembled RAG input, a lightweight speculative model produces an
importance score per token from its *deep-layer* hidden-state norms.  The
top-scoring tokens are refined into coherent semantic spans and finally mapped
into the target model's tokenizer space, yielding the set of tokens whose KV
must be recomputed instead of reused.

Pipeline (paper Fig. 4):

    2.2 Importance Score Estimation   ->  I_i  (Eq. 1),  T_init  (Eq. 2)
    2.3 Semantic Span Completion      ->  T^s  (Eq. 3-6)
    2.4 Cross-Tokenizer Alignment     ->  T    (Eq. 7)

Everything in this module is pure tensor/python logic and is unit-testable on
CPU without a GPU: the only piece that needs a real model is
``HiddenStateScorer``, which is isolated behind a tiny interface so tests can
inject synthetic hidden states.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch

from speccache.token_align import (
    CharSpan,
    build_alignment,
    build_alignment_map,
    segment_token_range,
    tokenize_segments,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class SpecCacheConfig:
    """Hyper-parameters of SpecCache.

    Defaults follow the paper: last-1/3 deep layers (Sec. 2.2 / Fig. 8),
    tau_smooth=0.4 and tau_cover=0.7 (Sec. 2.3), max span length 16.
    """

    # --- Sec. 2.2 importance scoring ---
    deep_layer_fraction: float = 1.0 / 3.0
    recompute_ratio: float = 0.15  # rho

    # --- Sec. 2.3 semantic span completion ---
    enable_span: bool = True
    tau_smooth: float = 0.4
    tau_cover: float = 0.7
    max_span_len: int = 16

    # Global budget control after span completion.  The paper states that the
    # expanded set is capped at "a maximum size" but does not give its value;
    # ``span_budget_scale`` is that cap expressed as a multiple of the initial
    # TopK budget K = ceil(rho * N).
    #
    #   budget_mode="expand" (paper-literal): T_init keeps the full budget K and
    #       span completion may grow the set up to ceil(scale * K).  The
    #       realized recompute ratio is therefore >= rho.
    #   budget_mode="fixed": T_init is shrunk to ceil(K / scale) so that after
    #       span completion the realized ratio lands back on ~rho.  Use this for
    #       a strictly iso-budget comparison against CacheBlend/EPIC.
    budget_mode: str = "expand"
    span_budget_scale: float = 1.2

    # Where the recomputation budget is enforced.
    #
    # Eq. (2) sizes the budget in the SPECULATIVE model's token space, but the
    # tokens actually recomputed live in the TARGET space, and Eq. (7) expands
    # each selection to every overlapping target sub-token.  When the two
    # tokenizers differ in granularity the realized target ratio drifts away
    # from rho -- measured on a real hotpotqa prompt, a 4x finer speculative
    # tokenizer turns rho=0.15 into 0.48.
    #
    #   align_budget="spec" (default, paper-literal): budget enforced in
    #       speculative space.  Correct and drift-free when both models share a
    #       tokenizer, which is the paper's main setting (LLaMA3-1B -> 8B).
    #   align_budget="target": after alignment, keep the highest-importance
    #       selections whose combined target image fits ceil(rho * N_target).
    #       Whole images are kept or dropped, so Eq. (7)'s no-partial-update
    #       guarantee still holds.  Use for iso-budget comparisons against
    #       CacheBlend/EPIC under mismatched tokenizers.
    align_budget: str = "spec"

    # Diagnostic: rank by ASCENDING importance instead of descending.
    #
    # Eq. (1) assumes large hidden-state norm implies large KV deviation, via
    # "value vectors are linear projections of hidden states".  Measured on
    # Qwen3, the highest-norm tokens are overwhelmingly function words -- the
    # attention-sink / massive-activation pattern -- and recomputing them
    # scores at or below a random selection.  If the norm correlates with
    # deviation in the opposite direction, inverting the ranking should recover
    # the signal.  Flipping it costs one line, so it is worth measuring rather
    # than assuming.
    invert_score: bool = False

    def __post_init__(self) -> None:
        if not 0.0 < self.deep_layer_fraction <= 1.0:
            raise ValueError(
                f"deep_layer_fraction must be in (0, 1], got {self.deep_layer_fraction}"
            )
        if not 0.0 <= self.recompute_ratio <= 1.0:
            raise ValueError(
                f"recompute_ratio must be in [0, 1], got {self.recompute_ratio}"
            )
        if self.max_span_len < 1:
            raise ValueError(f"max_span_len must be >= 1, got {self.max_span_len}")
        if self.budget_mode not in ("expand", "fixed"):
            raise ValueError(
                f"budget_mode must be 'expand' or 'fixed', got {self.budget_mode!r}"
            )
        if self.span_budget_scale < 1.0:
            raise ValueError(
                f"span_budget_scale must be >= 1, got {self.span_budget_scale}"
            )
        if self.align_budget not in ("spec", "target"):
            raise ValueError(
                f"align_budget must be 'spec' or 'target', got {self.align_budget!r}"
            )


# ---------------------------------------------------------------------------
# Sec. 2.2 -- Importance score estimation
# ---------------------------------------------------------------------------


def deep_layer_range(num_layers: int, fraction: float) -> Tuple[int, int]:
    """Return the inclusive 1-based layer range ``(D, S)`` of the deep layers.

    The paper defines the deep layers as the last ``fraction`` of the model
    (default: last one third).  With ``S`` decoder layers indexed 1..S,

        D = S - ceil(fraction * S) + 1

    so that ``S - D + 1 == ceil(fraction * S)`` layers are aggregated.
    """
    if num_layers < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    n_deep = max(1, min(num_layers, math.ceil(fraction * num_layers)))
    start = num_layers - n_deep + 1
    return start, num_layers


def importance_from_hidden_states(hidden_states: Sequence[torch.Tensor]) -> torch.Tensor:
    """Eq. (1): mean over deep layers of the per-token hidden-state l2 norm.

        I_i = 1 / (S - D + 1) * sum_{l=D}^{S} || h_i^(l) ||_2

    Args:
        hidden_states: the deep-layer hidden states, each ``[N, d]`` (or
            ``[1, N, d]``).  Only the layers that should be aggregated are
            passed in -- layer selection is the caller's job.

    Returns:
        ``[N]`` float32 tensor of importance scores.
    """
    if len(hidden_states) == 0:
        raise ValueError("importance_from_hidden_states got no layers")

    total: Optional[torch.Tensor] = None
    for h in hidden_states:
        if h.dim() == 3:
            if h.shape[0] != 1:
                raise ValueError(
                    f"expected batch size 1 for hidden states, got shape {tuple(h.shape)}"
                )
            h = h[0]
        if h.dim() != 2:
            raise ValueError(
                f"expected hidden states of shape [N, d], got {tuple(h.shape)}"
            )
        # float32 for a numerically stable norm over bf16/fp16 activations.
        norms = torch.linalg.vector_norm(h.to(torch.float32), ord=2, dim=-1)
        total = norms if total is None else total + norms

    assert total is not None
    return total / float(len(hidden_states))


def topk_indices(
    scores: torch.Tensor,
    k: int,
    candidates: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Eq. (2): the ``k`` highest-scoring token indices, returned sorted.

    Args:
        scores: ``[N]`` importance scores.
        k: budget.  Clamped to the number of candidates.
        candidates: optional ``[M]`` long tensor restricting the selection to a
            subset of positions (the RAG document region).  When given, the
            returned indices are still absolute positions into ``scores``.
    """
    if k <= 0:
        return torch.empty(0, dtype=torch.long, device=scores.device)

    if candidates is None:
        pool = torch.arange(scores.numel(), device=scores.device)
        pool_scores = scores
    else:
        pool = candidates
        pool_scores = scores[candidates]

    k = min(int(k), int(pool.numel()))
    if k <= 0:
        return torch.empty(0, dtype=torch.long, device=scores.device)

    _, local = torch.topk(pool_scores, k=k)
    return torch.sort(pool[local]).values


# ---------------------------------------------------------------------------
# Sec. 2.3 -- Semantic span completion
# ---------------------------------------------------------------------------


def normalize_scores(scores: torch.Tensor) -> torch.Tensor:
    """Eq. (3): min-max normalisation of the importance scores."""
    scores = scores.to(torch.float32)
    lo = torch.min(scores)
    hi = torch.max(scores)
    denom = hi - lo
    if float(denom) <= 0.0:
        # Degenerate (constant) signal: everything is equally (un)important.
        return torch.zeros_like(scores)
    return (scores - lo) / denom


def segment_spans(
    normalized: torch.Tensor,
    tau_smooth: float,
    max_span_len: int,
    region: Optional[Tuple[int, int]] = None,
    eps: float = 1e-6,
) -> List[Tuple[int, int]]:
    """Eq. (4): merge adjacent tokens into locally smooth spans.

        delta_i = | I~_{i+1} - I~_i | / I~_i

    Consecutive tokens are merged while ``delta_i < tau_smooth``.  Spans are
    capped at ``max_span_len`` tokens to prevent overly long merges.

    Args:
        normalized: ``[N]`` normalised importance scores.
        region: optional inclusive-exclusive ``(start, end)`` window to segment.
            Defaults to the whole sequence.

    Returns:
        List of inclusive ``(u_j, v_j)`` index intervals covering the region.
    """
    n = int(normalized.numel())
    start, end = (0, n) if region is None else region
    start = max(0, int(start))
    end = min(n, int(end))
    if end <= start:
        return []

    # Work on CPU floats: spans are a short, branchy, sequential computation.
    vals = normalized[start:end].detach().to("cpu", torch.float32).tolist()

    spans: List[Tuple[int, int]] = []
    span_start = 0
    for i in range(len(vals) - 1):
        cur = vals[i]
        nxt = vals[i + 1]
        delta = abs(nxt - cur) / max(abs(cur), eps)
        too_long = (i + 1 - span_start) >= max_span_len
        if delta >= tau_smooth or too_long:
            spans.append((start + span_start, start + i))
            span_start = i + 1
    spans.append((start + span_start, start + len(vals) - 1))
    return spans


def complete_spans(
    selected: torch.Tensor,
    spans: Sequence[Tuple[int, int]],
    tau_cover: float,
) -> torch.Tensor:
    """Eq. (5)-(6): fill in spans that are already sufficiently covered.

        r_j = |T_init ∩ [u_j, v_j]| / (v_j - u_j + 1)
        T^s = T_init ∪ ⋃_{r_j >= tau_cover} p_j
    """
    if len(spans) == 0 or selected.numel() == 0:
        return selected

    device = selected.device
    n_hint = max(int(selected.max().item()) + 1, max(v for _, v in spans) + 1)
    mask = torch.zeros(n_hint, dtype=torch.bool, device=device)
    mask[selected] = True

    # Prefix sums make the per-span coverage count O(1).
    cumulative = torch.cumsum(mask.to(torch.int32), dim=0)

    # Vectorized coverage: computing hits per span with .item() would issue one
    # GPU sync per span, and an 8K-token prompt produces thousands of spans.
    # This does the whole test in a few kernels and pays exactly one transfer.
    spans_t = torch.tensor(spans, dtype=torch.long, device=device)
    starts = spans_t[:, 0]
    ends = spans_t[:, 1]
    lengths = ends - starts + 1

    before = torch.where(
        starts > 0,
        cumulative[(starts - 1).clamp(min=0)],
        torch.zeros_like(starts, dtype=cumulative.dtype),
    )
    hits = cumulative[ends] - before
    keep = (lengths > 0) & (hits > 0) & (
        hits.to(torch.float32) / lengths.to(torch.float32) >= tau_cover
    )

    kept = spans_t[keep].tolist()  # the single device->host transfer
    added: List[int] = []
    for u, v in kept:
        added.extend(range(u, v + 1))

    if not added:
        return selected

    added_t = torch.tensor(added, dtype=torch.long, device=device)
    return torch.unique(torch.cat([selected, added_t]))


def enforce_budget(
    selected: torch.Tensor, scores: torch.Tensor, budget: int
) -> torch.Tensor:
    """Global budget control: keep the highest-importance tokens, sorted."""
    if budget <= 0:
        return torch.empty(0, dtype=torch.long, device=selected.device)
    if selected.numel() <= budget:
        return torch.sort(selected).values
    keep = torch.topk(scores[selected], k=int(budget)).indices
    return torch.sort(selected[keep]).values


# ---------------------------------------------------------------------------
# The selector
# ---------------------------------------------------------------------------


def fit_target_budget(
    spec_indices: Sequence[int],
    importance: torch.Tensor,
    images: Dict[int, List[int]],
    budget: int,
) -> List[int]:
    """Keep the most important selections whose target image fits ``budget``.

    Images are added whole, in descending speculative-importance order, so a
    selected token is never partially recomputed -- the property Eq. (7) exists
    to guarantee.  A token whose image would overflow the budget is skipped
    rather than ending the scan, so cheap high-importance selections behind an
    expensive one are still admitted.
    """
    if budget <= 0:
        return []

    ordered = sorted(
        (int(i) for i in spec_indices),
        key=lambda i: float(importance[i]),
        reverse=True,
    )
    kept: set = set()
    for i in ordered:
        image = images.get(i) or []
        if not image:
            continue
        if len(kept | set(image)) > budget:
            continue
        kept.update(image)
        if len(kept) == budget:
            break
    return sorted(kept)


@dataclass
class SelectionResult:
    """Outcome of one speculative token selection."""

    # Token indices in the TARGET model's index space, sorted ascending.
    target_indices: List[int]
    # Token indices in the SPECULATIVE model's index space (pre-alignment).
    spec_indices: List[int]
    # Number of candidate (document-region) tokens in each space.
    num_spec_candidates: int
    num_target_candidates: int
    # Wall-clock breakdown, seconds (paper Fig. 6: Score / Align / Prefill).
    # tokenize_time is the prompt tokenization both models need; the paper
    # folds it into neither Score nor Align, but it is real wall time on the
    # critical path here, so it is reported rather than left unattributed.
    score_time: float = 0.0
    align_time: float = 0.0
    tokenize_time: float = 0.0
    # TopK + span segmentation/completion (Eq. 2-6).
    span_time: float = 0.0
    # Realized recompute ratio over the target document region.
    realized_ratio: float = 0.0
    # Target indices ordered by descending importance, for diagnostics. The
    # main `target_indices` is position-sorted (the runtime's contract), which
    # says nothing about what the scorer actually considered important.
    top_target_indices: List[int] = field(default_factory=list)
    # Per-stage set sizes, for diagnostics.
    stage_sizes: Dict[str, int] = field(default_factory=dict)


def select_tokens(
    importance: torch.Tensor,
    *,
    config: SpecCacheConfig,
    candidate_region: Tuple[int, int],
) -> Tuple[torch.Tensor, Dict[str, int]]:
    """Run Sec. 2.2 TopK + Sec. 2.3 span completion over a candidate region.

    Args:
        importance: ``[N]`` per-token importance scores (Eq. 1).
        candidate_region: inclusive-exclusive ``(start, end)`` window of tokens
            eligible for recomputation.  In RAG this is the retrieved-document
            region: the leading system prompt is a true prefix (its KV is
            already exact) and the trailing user query is always recomputed, so
            neither competes for the budget.

    Returns:
        ``(indices, stage_sizes)`` where ``indices`` is a sorted long tensor of
        selected positions in ``importance``'s index space.
    """
    start, end = candidate_region
    start = max(0, int(start))
    end = min(int(importance.numel()), int(end))
    region_len = max(0, end - start)
    stage_sizes: Dict[str, int] = {"region": region_len}
    if region_len <= 0:
        return torch.empty(0, dtype=torch.long, device=importance.device), stage_sizes

    # Full budget K = ceil(rho * N) over the candidate region.
    budget = min(region_len, math.ceil(config.recompute_ratio * region_len))
    stage_sizes["budget"] = budget

    if not config.enable_span:
        selected = topk_indices(
            importance,
            budget,
            candidates=torch.arange(start, end, device=importance.device),
        )
        stage_sizes["init"] = int(selected.numel())
        stage_sizes["final"] = int(selected.numel())
        return selected, stage_sizes

    if config.budget_mode == "fixed":
        # Shrink the initial TopK so the post-completion set lands back on rho.
        init_budget = max(1, math.ceil(budget / config.span_budget_scale))
        max_size = budget
    else:
        init_budget = budget
        max_size = min(region_len, math.ceil(config.span_budget_scale * budget))
    stage_sizes["init_budget"] = init_budget
    stage_sizes["max_size"] = max_size

    # Eq. (2)
    initial = topk_indices(
        importance,
        init_budget,
        candidates=torch.arange(start, end, device=importance.device),
    )
    stage_sizes["init"] = int(initial.numel())

    # Eq. (3)-(4): segment the candidate region into locally smooth spans.
    #
    # Normalisation is scoped to the candidate region on purpose.  Eq. (4)
    # divides by the normalised score, i.e. by (I_i - min I), so the *minimum*
    # of whatever range is normalised rescales delta for every token.  Taking
    # the min over the whole prompt would let a single low-norm template token
    # in the system prefix -- which is never a selection candidate -- decide how
    # aggressively the document region is merged into spans.  (Measured on
    # random scores: one such token moves the mean span length from 1.6 to
    # 15.8.)  Scoping to the region makes segmentation depend only on the
    # tokens actually being segmented.
    normalized = torch.zeros_like(importance, dtype=torch.float32)
    normalized[start:end] = normalize_scores(importance[start:end])
    spans = segment_spans(
        normalized,
        tau_smooth=config.tau_smooth,
        max_span_len=config.max_span_len,
        region=(start, end),
    )
    stage_sizes["spans"] = len(spans)

    # Eq. (5)-(6): complete the sufficiently covered spans.
    completed = complete_spans(initial, spans, tau_cover=config.tau_cover)
    stage_sizes["completed"] = int(completed.numel())

    # Global budget control.
    final = enforce_budget(completed, importance, max_size)
    stage_sizes["final"] = int(final.numel())
    return final, stage_sizes


class HiddenStateScorer:
    """Runs the speculative model and returns deep-layer importance scores.

    Deep-layer hidden states are captured with forward hooks on the decoder
    layers rather than through ``output_hidden_states=True``.  HuggingFace
    applies the model's final RMSNorm to the *last* entry of
    ``outputs.hidden_states``, which rescales every token to a near-constant
    norm and would destroy exactly the magnitude signal Eq. (1) depends on.
    Hooks give the raw layer outputs h^(l) for every deep layer uniformly.
    """

    def __init__(
        self,
        model,
        num_layers: int,
        deep_layer_fraction: float = 1.0 / 3.0,
        layers_attr: str = "model.layers",
    ):
        self.model = model
        self.num_layers = int(num_layers)
        self.deep_start, self.deep_end = deep_layer_range(
            self.num_layers, deep_layer_fraction
        )
        self.layers_attr = layers_attr
        self._captured: Dict[int, torch.Tensor] = {}
        self._handles: List = []
        self._register_hooks()

    # -- hook plumbing ------------------------------------------------------

    def _resolve_layers(self):
        """Return ``(layers, parent)`` for the configured attribute path.

        The parent is the module that owns the decoder-layer list -- e.g.
        ``LlamaModel`` inside a ``LlamaForCausalLM``.  Running the forward pass
        on the parent instead of the full causal-LM skips the LM head, which
        for a 10K-token RAG prompt would otherwise materialize a
        ``[1, 10000, vocab]`` logits tensor (gigabytes) that we never read.
        """
        obj = self.model
        parts = self.layers_attr.split(".")
        for part in parts[:-1]:
            obj = getattr(obj, part)
        return getattr(obj, parts[-1]), obj

    def _make_hook(self, layer_id: int) -> Callable:
        def hook(_module, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            self._captured[layer_id] = hidden
            return None

        return hook

    def _register_hooks(self) -> None:
        layers, parent = self._resolve_layers()
        self.forward_module = parent
        # deep_start/deep_end are 1-based inclusive; layers list is 0-based.
        for layer_id in range(self.deep_start, self.deep_end + 1):
            module = layers[layer_id - 1]
            self._handles.append(module.register_forward_hook(self._make_hook(layer_id)))

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []

    # -- scoring ------------------------------------------------------------

    @torch.inference_mode()
    def score(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return ``[N]`` importance scores for a single sequence."""
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.shape[0] != 1:
            raise ValueError("HiddenStateScorer scores one sequence at a time")

        self._captured.clear()
        # Base transformer only -- the LM head is never needed for scoring.
        self.forward_module(input_ids=input_ids, use_cache=False)

        missing = [
            layer_id
            for layer_id in range(self.deep_start, self.deep_end + 1)
            if layer_id not in self._captured
        ]
        if missing:
            raise RuntimeError(f"deep layers {missing} produced no hidden states")

        ordered = [
            self._captured[layer_id]
            for layer_id in range(self.deep_start, self.deep_end + 1)
        ]
        scores = importance_from_hidden_states(ordered)
        self._captured.clear()
        return scores


class SpeculativeTokenSelector:
    """End-to-end Sec. 2.2 -> 2.3 -> 2.4 selection for one request.

    ``scorer`` may be a :class:`HiddenStateScorer` or any object exposing
    ``score(input_ids) -> Tensor[N]``, which keeps this class testable without
    a real model.
    """

    def __init__(
        self,
        scorer,
        spec_tokenizer,
        target_tokenizer,
        config: SpecCacheConfig,
        device: str = "cuda",
    ):
        self.scorer = scorer
        self.spec_tokenizer = spec_tokenizer
        self.target_tokenizer = target_tokenizer
        self.config = config
        self.device = device

    def select(
        self,
        segments: Sequence[str],
        doc_segment_range: Tuple[int, int],
    ) -> SelectionResult:
        """Select the tokens to recompute for one assembled RAG prompt.

        Args:
            segments: the prompt split at chunk boundaries, exactly as the
                serving runtime splits it on ``BLEND_SEP``.  The concatenation
                ``"".join(segments)`` is the text both models consume, so the
                two tokenizations share one character space (Sec. 2.4).
            doc_segment_range: inclusive-exclusive range of *segment* indices
                that hold retrieved documents.  Segments outside it (system
                prefix, trailing query) are not selection candidates.

        Returns:
            A :class:`SelectionResult` whose ``target_indices`` are positions in
            the target model's flattened token sequence.
        """
        import time

        # -- tokenize both models over one shared character space -----------
        t_tok = time.perf_counter()
        target_spans = tokenize_segments(self.target_tokenizer, segments)
        spec_spans = tokenize_segments(self.spec_tokenizer, segments)
        tokenize_time = time.perf_counter() - t_tok

        # Both tokenizations are tagged with the same segment indices, so the
        # document region maps exactly -- no character arithmetic needed.
        spec_doc_range = segment_token_range(spec_spans, doc_segment_range)
        target_doc_range = segment_token_range(target_spans, doc_segment_range)

        # -- Sec. 2.2: importance scores from the speculative model ---------
        spec_ids = torch.tensor(
            [s.token_id for s in spec_spans], dtype=torch.long, device=self.device
        )
        t0 = time.perf_counter()
        importance = self.scorer.score(spec_ids)
        score_time = time.perf_counter() - t0

        if int(importance.numel()) != len(spec_spans):
            raise RuntimeError(
                f"scorer returned {int(importance.numel())} scores for "
                f"{len(spec_spans)} speculative tokens"
            )

        if self.config.invert_score:
            # Negating before everything else flips TopK, the span smoothness
            # signal and the budget ranking together, so the whole pipeline
            # operates consistently on the inverted preference.
            importance = -importance

        # -- Sec. 2.2 TopK + Sec. 2.3 span completion -----------------------
        t_sel = time.perf_counter()
        selected, stage_sizes = select_tokens(
            importance, config=self.config, candidate_region=spec_doc_range
        )
        spec_indices = [int(x) for x in selected.tolist()]
        span_time = time.perf_counter() - t_sel

        # -- Sec. 2.4: cross-tokenizer alignment (Eq. 7) --------------------
        t1 = time.perf_counter()
        lo, hi = target_doc_range
        if self.config.align_budget == "target":
            images = build_alignment_map(spec_spans, target_spans, spec_indices)
            images = {
                i: [j for j in image if lo <= j < hi] for i, image in images.items()
            }
            target_budget = min(
                max(0, hi - lo),
                math.ceil(self.config.recompute_ratio * max(0, hi - lo)),
            )
            target_indices = fit_target_budget(
                spec_indices, importance, images, target_budget
            )
        else:
            target_indices = build_alignment(spec_spans, target_spans, spec_indices)
        # Never let alignment leak outside the document region: the system
        # prefix is reused verbatim and the query is appended by the runtime.
        target_indices = [i for i in target_indices if lo <= i < hi]
        align_time = time.perf_counter() - t1

        # Rank the selection by importance so callers can inspect what the
        # scorer actually preferred, not just where it landed in the prompt.
        by_importance = sorted(
            spec_indices, key=lambda i: float(importance[i]), reverse=True
        )[:40]
        ranked_images = build_alignment_map(spec_spans, target_spans, by_importance)
        top_target: List[int] = []
        seen_top = set()
        for i in by_importance:
            for j in ranked_images.get(i, []):
                if lo <= j < hi and j not in seen_top:
                    seen_top.add(j)
                    top_target.append(j)

        target_region_len = max(0, hi - lo)
        realized = (
            len(target_indices) / target_region_len if target_region_len > 0 else 0.0
        )

        return SelectionResult(
            target_indices=target_indices,
            spec_indices=spec_indices,
            num_spec_candidates=max(0, spec_doc_range[1] - spec_doc_range[0]),
            num_target_candidates=target_region_len,
            score_time=score_time,
            align_time=align_time,
            tokenize_time=tokenize_time,
            span_time=span_time,
            realized_ratio=realized,
            top_target_indices=top_target,
            stage_sizes=stage_sizes,
        )


__all__ = [
    "CharSpan",
    "HiddenStateScorer",
    "SelectionResult",
    "SpecCacheConfig",
    "SpeculativeTokenSelector",
    "build_alignment",
    "fit_target_budget",
    "complete_spans",
    "deep_layer_range",
    "enforce_budget",
    "importance_from_hidden_states",
    "normalize_scores",
    "segment_spans",
    "segment_token_range",
    "select_tokens",
    "tokenize_segments",
    "topk_indices",
]
