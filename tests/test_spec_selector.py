"""Unit tests for SpecCache's importance scoring and span completion.

Covers paper Eq. (1)-(6) plus the end-to-end selector.  Everything runs on CPU;
the HiddenStateScorer test builds a randomly-initialised tiny Llama so the hook
mechanism is exercised against a real HuggingFace module tree without any
download.
"""

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fake_tokenizers import FixedWidthFastTokenizer, WhitespaceFastTokenizer  # noqa: E402
from speccache.spec_selector import (  # noqa: E402
    SpecCacheConfig,
    SpeculativeTokenSelector,
    complete_spans,
    deep_layer_range,
    enforce_budget,
    importance_from_hidden_states,
    normalize_scores,
    segment_spans,
    select_tokens,
    topk_indices,
)


# --- Eq. (1): deep-layer aggregation ---------------------------------------


def test_deep_layer_range_last_third():
    # 32 layers -> ceil(32/3) = 11 deep layers -> 22..32
    assert deep_layer_range(32, 1.0 / 3.0) == (22, 32)
    assert deep_layer_range(32, 1.0 / 3.0)[1] - deep_layer_range(32, 1.0 / 3.0)[0] + 1 == 11


@pytest.mark.parametrize(
    "num_layers,fraction,expected",
    [
        (36, 1.0 / 3.0, (25, 36)),  # exactly 12
        (16, 1.0 / 3.0, (11, 16)),  # ceil(5.33) = 6
        (1, 1.0 / 3.0, (1, 1)),
        (32, 1.0, (1, 32)),  # "all layers" ablation
        (32, 2.0 / 3.0, (11, 32)),  # "last 2/3" ablation
        (32, 1e-9, (32, 32)),  # degenerates to "last layer"
    ],
)
def test_deep_layer_range_variants(num_layers, fraction, expected):
    assert deep_layer_range(num_layers, fraction) == expected


def test_deep_layer_range_rejects_bad_input():
    with pytest.raises(ValueError):
        deep_layer_range(0, 1.0 / 3.0)


def test_importance_is_mean_of_l2_norms():
    # Two layers, three tokens, hidden size 4.
    h1 = torch.tensor([[3.0, 4.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    h2 = torch.tensor([[0.0, 0.0, 6.0, 8.0], [2.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    got = importance_from_hidden_states([h1, h2])
    expected = torch.tensor([(5.0 + 10.0) / 2, (1.0 + 2.0) / 2, (0.0 + 2.0) / 2])
    assert torch.allclose(got, expected)


def test_importance_accepts_batched_shape():
    h = torch.randn(1, 7, 5)
    flat = importance_from_hidden_states([h[0]])
    batched = importance_from_hidden_states([h])
    assert torch.allclose(flat, batched)


def test_importance_rejects_batch_gt_one():
    with pytest.raises(ValueError):
        importance_from_hidden_states([torch.randn(2, 7, 5)])


def test_importance_rejects_empty():
    with pytest.raises(ValueError):
        importance_from_hidden_states([])


# --- Eq. (2): TopK ---------------------------------------------------------


def test_topk_returns_sorted_positions():
    scores = torch.tensor([0.1, 0.9, 0.5, 0.7, 0.2])
    assert topk_indices(scores, 3).tolist() == [1, 2, 3]


def test_topk_restricted_to_candidates_returns_absolute_indices():
    scores = torch.tensor([9.0, 9.0, 0.5, 0.7, 0.2])
    candidates = torch.tensor([2, 3, 4])
    # The two big scores at 0,1 are outside the candidate region and must not win.
    assert topk_indices(scores, 2, candidates=candidates).tolist() == [2, 3]


def test_topk_clamps_to_available():
    scores = torch.tensor([0.1, 0.2])
    assert topk_indices(scores, 10).tolist() == [0, 1]
    assert topk_indices(scores, 0).numel() == 0


# --- Eq. (3): normalisation ------------------------------------------------


def test_normalize_maps_to_unit_interval():
    scores = torch.tensor([2.0, 4.0, 6.0])
    out = normalize_scores(scores)
    assert torch.allclose(out, torch.tensor([0.0, 0.5, 1.0]))


def test_normalize_constant_signal_is_zeros():
    out = normalize_scores(torch.full((5,), 3.0))
    assert torch.allclose(out, torch.zeros(5))


# --- Eq. (4): span segmentation --------------------------------------------


def test_segment_spans_merges_smooth_runs_and_breaks_on_jumps():
    # Flat run, then a large relative jump, then another flat run.
    normalized = torch.tensor([0.50, 0.51, 0.52, 0.95, 0.96])
    spans = segment_spans(normalized, tau_smooth=0.4, max_span_len=16)
    assert spans == [(0, 2), (3, 4)]


def test_segment_spans_respects_max_length():
    normalized = torch.full((10,), 0.5)  # perfectly smooth -> one span if uncapped
    assert segment_spans(normalized, tau_smooth=0.4, max_span_len=16) == [(0, 9)]
    assert segment_spans(normalized, tau_smooth=0.4, max_span_len=4) == [
        (0, 3),
        (4, 7),
        (8, 9),
    ]


def test_segment_spans_covers_region_exactly():
    normalized = torch.rand(20)
    spans = segment_spans(normalized, tau_smooth=0.4, max_span_len=6, region=(5, 15))
    assert spans[0][0] == 5
    assert spans[-1][1] == 14
    # Contiguous, non-overlapping cover of the region.
    for (_, prev_end), (next_start, _) in zip(spans, spans[1:]):
        assert next_start == prev_end + 1


def test_segment_spans_empty_region():
    assert segment_spans(torch.rand(10), 0.4, 16, region=(4, 4)) == []


def test_segment_spans_zero_score_does_not_divide_by_zero():
    normalized = torch.tensor([0.0, 0.0, 1.0])
    spans = segment_spans(normalized, tau_smooth=0.4, max_span_len=16)
    assert spans  # no exception, and a valid cover
    assert spans[0][0] == 0 and spans[-1][1] == 2


# --- Eq. (5)-(6): coverage-based completion --------------------------------


def test_complete_spans_fills_sufficiently_covered_span():
    selected = torch.tensor([0, 1, 2])  # 3 of 4 tokens in span (0,3) -> r = 0.75
    spans = [(0, 3)]
    out = complete_spans(selected, spans, tau_cover=0.7)
    assert out.tolist() == [0, 1, 2, 3]


def test_complete_spans_leaves_undercovered_span_alone():
    selected = torch.tensor([0])  # 1 of 4 -> r = 0.25
    out = complete_spans(selected, [(0, 3)], tau_cover=0.7)
    assert out.tolist() == [0]


def test_complete_spans_ignores_uncovered_span():
    selected = torch.tensor([5])
    out = complete_spans(selected, [(0, 3), (5, 5)], tau_cover=0.7)
    assert out.tolist() == [5]


def test_complete_spans_is_the_new_york_city_example():
    """Paper's motivating case: 'New' and 'City' selected, 'York' filled in."""
    # tokens 10='New', 11='York', 12='City'
    selected = torch.tensor([10, 12])
    spans = [(10, 12)]  # r = 2/3 >= 0.6
    out = complete_spans(selected, spans, tau_cover=0.6)
    assert out.tolist() == [10, 11, 12]


def test_complete_spans_empty_selection_is_noop():
    out = complete_spans(torch.empty(0, dtype=torch.long), [(0, 3)], tau_cover=0.1)
    assert out.numel() == 0


# --- global budget control -------------------------------------------------


def test_enforce_budget_keeps_highest_scoring():
    scores = torch.tensor([0.1, 0.9, 0.5, 0.7])
    selected = torch.tensor([0, 1, 2, 3])
    assert enforce_budget(selected, scores, 2).tolist() == [1, 3]


def test_enforce_budget_is_noop_when_under():
    scores = torch.rand(4)
    selected = torch.tensor([3, 1])
    assert enforce_budget(selected, scores, 10).tolist() == [1, 3]


# --- select_tokens end to end ----------------------------------------------


def _ramp_scores(n: int) -> torch.Tensor:
    return torch.linspace(0.0, 1.0, n)


def test_select_tokens_stays_inside_candidate_region():
    scores = torch.zeros(100)
    scores[:10] = 100.0  # huge scores outside the region must be ignored
    scores[95:] = 100.0
    scores[40:50] = 1.0
    out, _ = select_tokens(
        scores,
        config=SpecCacheConfig(recompute_ratio=0.2, enable_span=False),
        candidate_region=(20, 80),
    )
    assert out.numel() > 0
    assert int(out.min()) >= 20 and int(out.max()) < 80


def test_select_tokens_budget_without_span_is_exactly_ceil_rho_n():
    scores = _ramp_scores(200)
    region = (0, 200)
    for rho in (0.1, 0.15, 0.2, 0.25):
        out, sizes = select_tokens(
            scores,
            config=SpecCacheConfig(recompute_ratio=rho, enable_span=False),
            candidate_region=region,
        )
        assert int(out.numel()) == math.ceil(rho * 200)
        assert sizes["budget"] == math.ceil(rho * 200)


def test_select_tokens_expand_mode_never_exceeds_scaled_budget():
    torch.manual_seed(0)
    scores = torch.rand(500)
    cfg = SpecCacheConfig(
        recompute_ratio=0.15, budget_mode="expand", span_budget_scale=1.2
    )
    out, sizes = select_tokens(scores, config=cfg, candidate_region=(0, 500))
    budget = math.ceil(0.15 * 500)
    assert int(out.numel()) >= budget  # span completion only ever adds
    assert int(out.numel()) <= math.ceil(1.2 * budget)
    assert sizes["max_size"] == math.ceil(1.2 * budget)


def test_select_tokens_fixed_mode_lands_on_rho():
    torch.manual_seed(0)
    scores = torch.rand(500)
    cfg = SpecCacheConfig(
        recompute_ratio=0.15, budget_mode="fixed", span_budget_scale=1.2
    )
    out, _ = select_tokens(scores, config=cfg, candidate_region=(0, 500))
    assert int(out.numel()) <= math.ceil(0.15 * 500)


def test_select_tokens_span_completion_changes_the_set():
    """With a spiky signal, span completion must alter the selection."""
    torch.manual_seed(3)
    scores = torch.rand(300) * 0.1
    # A coherent high-importance phrase with one weak token in the middle.
    scores[100:104] = torch.tensor([0.90, 0.91, 0.55, 0.92])
    region = (0, 300)
    cfg_no_span = SpecCacheConfig(recompute_ratio=0.01, enable_span=False)
    cfg_span = SpecCacheConfig(
        recompute_ratio=0.01, enable_span=True, tau_smooth=0.9, tau_cover=0.5
    )
    without, _ = select_tokens(scores, config=cfg_no_span, candidate_region=region)
    with_span, _ = select_tokens(scores, config=cfg_span, candidate_region=region)
    assert set(without.tolist()) != set(with_span.tolist())
    assert set(without.tolist()).issubset(set(with_span.tolist()))


def test_select_tokens_empty_region():
    out, sizes = select_tokens(
        torch.rand(10), config=SpecCacheConfig(), candidate_region=(5, 5)
    )
    assert out.numel() == 0
    assert sizes["region"] == 0


def test_select_tokens_output_is_sorted_and_unique():
    torch.manual_seed(1)
    scores = torch.rand(400)
    out, _ = select_tokens(
        scores, config=SpecCacheConfig(recompute_ratio=0.2), candidate_region=(50, 350)
    )
    values = out.tolist()
    assert values == sorted(values)
    assert len(values) == len(set(values))


# --- config validation -----------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"deep_layer_fraction": 0.0},
        {"deep_layer_fraction": 1.5},
        {"recompute_ratio": -0.1},
        {"recompute_ratio": 1.5},
        {"max_span_len": 0},
        {"budget_mode": "nonsense"},
        {"span_budget_scale": 0.5},
    ],
)
def test_config_rejects_invalid(kwargs):
    with pytest.raises(ValueError):
        SpecCacheConfig(**kwargs)


# --- HiddenStateScorer against a real (tiny, random) Llama -----------------


def _tiny_llama(num_layers: int = 6):
    transformers = pytest.importorskip("transformers")
    config = transformers.LlamaConfig(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(config)
    model.eval()
    return model


def test_hidden_state_scorer_hooks_capture_only_deep_layers():
    from speccache.spec_selector import HiddenStateScorer

    model = _tiny_llama(num_layers=6)
    scorer = HiddenStateScorer(model, num_layers=6, deep_layer_fraction=1.0 / 3.0)
    try:
        # ceil(6/3) = 2 deep layers -> layers 5 and 6
        assert (scorer.deep_start, scorer.deep_end) == (5, 6)
        ids = torch.randint(0, 256, (1, 24))
        scores = scorer.score(ids)
        assert scores.shape == (24,)
        assert torch.isfinite(scores).all()
        assert float(scores.min()) >= 0.0
    finally:
        scorer.close()


def test_hidden_state_scorer_avoids_final_norm_flattening():
    """Raw layer outputs must retain magnitude spread that the final RMSNorm removes."""
    from speccache.spec_selector import HiddenStateScorer

    model = _tiny_llama(num_layers=6)
    ids = torch.randint(0, 256, (1, 32))

    scorer = HiddenStateScorer(model, num_layers=6, deep_layer_fraction=1.0 / 3.0)
    try:
        hooked = scorer.score(ids)
    finally:
        scorer.close()

    with torch.inference_mode():
        out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
    normed_last = out.hidden_states[-1][0]
    normed_spread = torch.linalg.vector_norm(normed_last.float(), dim=-1)

    # The post-norm layer has a far tighter norm distribution than the hooked
    # signal, which is exactly why the scorer bypasses it.
    assert hooked.std() > 0
    assert normed_spread.std() / normed_spread.mean() < hooked.std() / hooked.mean()


def test_hidden_state_scorer_skips_the_lm_head():
    """Scoring must run the base transformer, never the vocab projection.

    On a 10K-token RAG prompt the LM head would materialize a
    [1, 10000, vocab] logits tensor that is never read.
    """
    from speccache.spec_selector import HiddenStateScorer

    model = _tiny_llama(num_layers=6)
    scorer = HiddenStateScorer(model, num_layers=6)
    try:
        assert scorer.forward_module is model.model
        assert not hasattr(scorer.forward_module, "lm_head")

        calls = []
        original = model.lm_head.forward
        model.lm_head.forward = lambda *a, **k: calls.append(1) or original(*a, **k)
        try:
            scorer.score(torch.randint(0, 256, (1, 16)))
        finally:
            model.lm_head.forward = original
        assert calls == [], "lm_head must not run during importance scoring"
    finally:
        scorer.close()


def test_hidden_state_scorer_close_removes_hooks():
    from speccache.spec_selector import HiddenStateScorer

    model = _tiny_llama(num_layers=6)
    scorer = HiddenStateScorer(model, num_layers=6)
    layer = model.model.layers[5]
    assert len(layer._forward_hooks) == 1
    scorer.close()
    assert len(layer._forward_hooks) == 0


# --- SpeculativeTokenSelector end to end -----------------------------------


class _ScriptedScorer:
    """Returns a fixed score vector, so selection is fully deterministic."""

    def __init__(self, scores: torch.Tensor):
        self.scores = scores
        self.calls = 0

    def score(self, input_ids: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        n = int(input_ids.numel())
        assert n == int(self.scores.numel()), (n, int(self.scores.numel()))
        return self.scores


def _build_segments():
    system = "SYSTEM PROMPT HERE "
    docs = ["alpha beta gamma delta ", "epsilon zeta eta theta ", "iota kappa lambda mu "]
    query = "QUESTION TEXT"
    return [system] + docs + [query], (1, 1 + len(docs))


def test_selector_end_to_end_returns_target_indices_in_doc_region():
    segments, doc_range = _build_segments()
    spec_tok = WhitespaceFastTokenizer()
    target_tok = FixedWidthFastTokenizer(width=3)

    from speccache.token_align import segment_token_range, tokenize_segments

    spec_spans = tokenize_segments(spec_tok, segments)
    scores = torch.zeros(len(spec_spans))
    spec_lo, spec_hi = segment_token_range(spec_spans, doc_range)
    # Make two document words dominant.
    scores[spec_lo + 1] = 5.0
    scores[spec_lo + 4] = 4.0

    selector = SpeculativeTokenSelector(
        _ScriptedScorer(scores),
        spec_tok,
        target_tok,
        SpecCacheConfig(recompute_ratio=0.2, enable_span=False),
        device="cpu",
    )
    result = selector.select(segments, doc_range)

    target_spans = tokenize_segments(target_tok, segments)
    lo, hi = segment_token_range(target_spans, doc_range)
    assert result.target_indices
    assert all(lo <= i < hi for i in result.target_indices)
    assert result.target_indices == sorted(set(result.target_indices))
    assert result.num_target_candidates == hi - lo
    assert 0.0 < result.realized_ratio <= 1.0


def test_selector_never_selects_system_or_query_tokens():
    segments, doc_range = _build_segments()
    spec_tok = WhitespaceFastTokenizer()
    target_tok = FixedWidthFastTokenizer(width=2)

    from speccache.token_align import tokenize_segments

    spec_spans = tokenize_segments(spec_tok, segments)
    # Put ALL the mass on the system prompt and the query.
    scores = torch.zeros(len(spec_spans))
    scores[0] = 100.0
    scores[-1] = 100.0

    selector = SpeculativeTokenSelector(
        _ScriptedScorer(scores),
        spec_tok,
        target_tok,
        SpecCacheConfig(recompute_ratio=0.5, enable_span=False),
        device="cpu",
    )
    result = selector.select(segments, doc_range)

    target_spans = tokenize_segments(target_tok, segments)
    for i in result.target_indices:
        assert doc_range[0] <= target_spans[i].segment < doc_range[1]


def test_selector_reports_timing_and_stage_sizes():
    segments, doc_range = _build_segments()
    spec_tok = WhitespaceFastTokenizer()
    from speccache.token_align import tokenize_segments

    scores = torch.rand(len(tokenize_segments(spec_tok, segments)))
    selector = SpeculativeTokenSelector(
        _ScriptedScorer(scores),
        spec_tok,
        FixedWidthFastTokenizer(width=3),
        SpecCacheConfig(recompute_ratio=0.25),
        device="cpu",
    )
    result = selector.select(segments, doc_range)
    assert result.score_time >= 0.0
    assert result.align_time >= 0.0
    assert "budget" in result.stage_sizes
    assert "final" in result.stage_sizes


def test_selector_rejects_scorer_length_mismatch():
    segments, doc_range = _build_segments()
    selector = SpeculativeTokenSelector(
        _ScriptedScorer(torch.rand(3)),
        WhitespaceFastTokenizer(),
        FixedWidthFastTokenizer(width=3),
        SpecCacheConfig(),
        device="cpu",
    )
    with pytest.raises(AssertionError):
        selector.select(segments, doc_range)


# --- normalization scope (Eq. 3/4 robustness) ------------------------------


def test_span_segmentation_ignores_tokens_outside_the_candidate_region():
    """Eq. 4 divides by (I_i - min I), so the min must come from the region.

    Normalising over the whole prompt would let a single low-norm token in the
    system prefix -- never a selection candidate -- rescale delta for every
    document token and decide how aggressively spans merge.
    """
    torch.manual_seed(0)
    n, lo, hi = 400, 50, 350
    scores = torch.rand(n) * 0.2 + 0.5
    cfg = SpecCacheConfig(recompute_ratio=0.15)

    baseline, base_sizes = select_tokens(scores, config=cfg, candidate_region=(lo, hi))

    for outlier in (0.0, 50.0, -3.0):
        perturbed = scores.clone()
        perturbed[0] = outlier  # outside [lo, hi)
        got, sizes = select_tokens(perturbed, config=cfg, candidate_region=(lo, hi))
        assert sizes["spans"] == base_sizes["spans"], (
            f"out-of-region score {outlier} changed span segmentation"
        )
        assert got.tolist() == baseline.tolist(), (
            f"out-of-region score {outlier} changed the selection"
        )


def test_span_segmentation_still_responds_to_in_region_signal():
    """The scoping fix must not make segmentation insensitive to real signal."""
    torch.manual_seed(0)
    n, lo, hi = 400, 50, 350
    scores = torch.rand(n) * 0.2 + 0.5
    cfg = SpecCacheConfig(recompute_ratio=0.15)
    _, base_sizes = select_tokens(scores, config=cfg, candidate_region=(lo, hi))

    perturbed = scores.clone()
    perturbed[lo + 5] = 0.0  # a genuine low-norm token inside the region
    _, sizes = select_tokens(perturbed, config=cfg, candidate_region=(lo, hi))
    assert sizes["spans"] != base_sizes["spans"]


# --- cross-tokenizer budget drift (Eq. 2 vs Eq. 7) -------------------------


def _drift_setup(spec_width, target_width, n_docs=8, doc_len=400):
    from speccache.token_align import tokenize_segments

    segments = ["SYSTEM "] + [f"passage {i} " + "word " * doc_len for i in range(n_docs)] + ["QUERY"]
    doc_range = (1, 1 + n_docs)
    spec_tok = FixedWidthFastTokenizer(width=spec_width)
    target_tok = FixedWidthFastTokenizer(width=target_width, vocab_base=9000)
    n = len(tokenize_segments(spec_tok, segments))
    scorer = type("S", (), {"score": lambda self, ids: torch.rand(n)})()
    return segments, doc_range, spec_tok, target_tok, scorer


def _realized(align_budget, spec_width, target_width, rho=0.15):
    segments, doc_range, spec_tok, target_tok, scorer = _drift_setup(
        spec_width, target_width
    )
    torch.manual_seed(0)
    selector = SpeculativeTokenSelector(
        scorer,
        spec_tok,
        target_tok,
        SpecCacheConfig(recompute_ratio=rho, align_budget=align_budget),
        device="cpu",
    )
    return selector.select(segments, doc_range).realized_ratio


def test_spec_space_budget_drifts_when_the_target_tokenizer_is_coarser():
    """Documents the paper-literal behaviour rather than hiding it.

    Eq. 2 sizes the budget in speculative tokens; Eq. 7 expands each pick to
    every overlapping target token. A coarser target tokenizer therefore
    recomputes far more than rho.
    """
    same = _realized("spec", 4, 4)
    coarser_target = _realized("spec", 4, 16)
    assert same == pytest.approx(0.15, abs=0.02)
    assert coarser_target > 2 * 0.15


def test_target_space_budget_holds_the_ratio_at_rho():
    for spec_w, target_w in ((4, 4), (4, 16), (16, 4)):
        got = _realized("target", spec_w, target_w)
        assert got == pytest.approx(0.15, abs=0.01), (spec_w, target_w, got)


def test_target_space_budget_never_exceeds_the_budget():
    from speccache.token_align import segment_token_range, tokenize_segments

    segments, doc_range, spec_tok, target_tok, scorer = _drift_setup(4, 16)
    torch.manual_seed(0)
    selector = SpeculativeTokenSelector(
        scorer, spec_tok, target_tok,
        SpecCacheConfig(recompute_ratio=0.15, align_budget="target"), device="cpu",
    )
    result = selector.select(segments, doc_range)
    spans = tokenize_segments(target_tok, segments)
    lo, hi = segment_token_range(spans, doc_range)
    assert len(result.target_indices) <= math.ceil(0.15 * (hi - lo))


def test_fit_target_budget_keeps_images_whole():
    """Eq. 7's no-partial-update guarantee must survive budget fitting."""
    from speccache.spec_selector import fit_target_budget

    importance = torch.tensor([0.9, 0.8, 0.7])
    images = {0: [10, 11], 1: [20, 21, 22], 2: [30]}
    kept = fit_target_budget([0, 1, 2], importance, images, budget=3)
    # Image 0 (2 tokens) then image 2 (1 token) fits; image 1 would overflow.
    assert kept == [10, 11, 30]


def test_fit_target_budget_skips_rather_than_stops():
    from speccache.spec_selector import fit_target_budget

    importance = torch.tensor([0.9, 0.8])
    images = {0: [1, 2, 3, 4, 5], 1: [7]}
    # The most important image does not fit; the next one still should.
    assert fit_target_budget([0, 1], importance, images, budget=2) == [7]


def test_fit_target_budget_zero_budget_is_empty():
    from speccache.spec_selector import fit_target_budget

    assert fit_target_budget([0], torch.tensor([1.0]), {0: [5]}, budget=0) == []


def test_config_rejects_invalid_align_budget():
    with pytest.raises(ValueError):
        SpecCacheConfig(align_budget="nope")
