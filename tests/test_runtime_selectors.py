"""Tests that exercise the REAL runtime selectors from srt/utils/indice_select.py.

``cache_blender_info.py`` has no sglang-internal imports, so both it and
``indice_select.py`` can be loaded straight out of ``srt_overlay/`` and driven
with CPU tensors.  That
makes ``IndiceSelector._compute_external`` (SpecCache/EPIC) and
``_compute_deviation`` (CacheBlend) -- the two selection paths added by this
repo's runtime overlay -- testable without a GPU or a built SGLang.

This is the join point between the client-side selection and the runtime, so it
is where a silent index-space mistake would do the most damage.
"""

import importlib.util
import os
import sys
import types

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _load_runtime_modules():
    """Load the real runtime modules under stub sglang package names."""
    if "sglang.srt.utils.indice_select" in sys.modules:
        return sys.modules["sglang.srt.utils.indice_select"]

    for name in ("sglang", "sglang.srt", "sglang.srt.utils"):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = []  # mark as a package
            sys.modules[name] = module

    def _load(mod_name, path):
        spec = importlib.util.spec_from_file_location(mod_name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
        return module

    overlay = os.path.join(REPO, "srt_overlay", "utils")
    _load(
        "sglang.srt.utils.cache_blender_info",
        os.path.join(overlay, "cache_blender_info.py"),
    )
    return _load(
        "sglang.srt.utils.indice_select",
        os.path.join(overlay, "indice_select.py"),
    )


indice_select = _load_runtime_modules()
cache_blender_info = sys.modules["sglang.srt.utils.cache_blender_info"]

IndiceSelector = indice_select.IndiceSelector
BatchBlendInfo = cache_blender_info.BatchBlendInfo
SelectMode = cache_blender_info.SelectMode


# --- helpers ---------------------------------------------------------------

# One request: system chunk, three doc chunks, query chunk.
CHUNK_LENS = [10, 20, 30, 40, 5]
#   system  [ 0, 10)
#   doc 1   [10, 30)
#   doc 2   [30, 60)
#   doc 3   [60, 100)
#   query   [100, 105)
DOC_START, DOC_END = 10, 100
QUERY_START, QUERY_END = 100, 105


def _make_info(select_mode, ratio=0.2, recompute_indices=None, chunk_lens=None):
    chunk_lens = chunk_lens or CHUNK_LENS
    info = BatchBlendInfo()
    bounds = [0]
    for length in chunk_lens:
        bounds.append(bounds[-1] + length)
    info.chunk_loc_list = torch.tensor(bounds, dtype=torch.long)
    info.chunk_lens = torch.tensor(chunk_lens, dtype=torch.long)
    # Batch size 1: req_len_list holds the cumulative chunk count.
    info.req_len_list = torch.tensor([len(chunk_lens)], dtype=torch.long)
    info.select_mode = select_mode
    info.ratio = ratio
    info.recompute_indices = recompute_indices
    return info


def _query_indices():
    return list(range(QUERY_START, QUERY_END))


# --- SelectMode.EXTERNAL (SpecCache / EPIC) --------------------------------


def test_external_appends_the_query_chunk_last():
    """LogitsProcessor takes cumsum(blend_seq_lens)-1 as the row that generates."""
    info = _make_info(SelectMode.EXTERNAL, recompute_indices=[15, 42, 77])
    indices, lens = IndiceSelector.select(info)

    values = indices.tolist()
    assert values == [15, 42, 77] + _query_indices()
    assert values[-1] == QUERY_END - 1, "the final query token must come last"
    assert lens.tolist() == [len(values)]


def test_external_sorts_and_deduplicates():
    info = _make_info(SelectMode.EXTERNAL, recompute_indices=[77, 15, 42, 15, 77])
    indices, _ = IndiceSelector.select(info)
    assert indices.tolist() == [15, 42, 77] + _query_indices()


def test_external_clips_indices_outside_the_document_region():
    """System-prefix and query indices must not be honoured as doc selections."""
    info = _make_info(
        SelectMode.EXTERNAL,
        # 0..9 is the system chunk, 100.. is the query, 999 is out of range.
        recompute_indices=[0, 5, 9, 15, 99, 100, 104, 999],
    )
    indices, _ = IndiceSelector.select(info)
    values = indices.tolist()
    # Only 15 and 99 are inside [10, 100).
    assert values == [15, 99] + _query_indices()


def test_external_empty_selection_still_recomputes_the_query():
    info = _make_info(SelectMode.EXTERNAL, recompute_indices=[])
    indices, lens = IndiceSelector.select(info)
    assert indices.tolist() == _query_indices()
    assert lens.tolist() == [len(_query_indices())]


def test_external_requires_recompute_indices():
    info = _make_info(SelectMode.EXTERNAL, recompute_indices=None)
    with pytest.raises(ValueError, match="recompute_indices"):
        IndiceSelector.select(info)


def test_external_accepts_the_full_document_region():
    info = _make_info(
        SelectMode.EXTERNAL, recompute_indices=list(range(DOC_START, DOC_END))
    )
    indices, _ = IndiceSelector.select(info)
    assert indices.tolist() == list(range(DOC_START, QUERY_END))


def test_external_rejects_a_flat_list_for_a_multi_request_batch():
    info = _make_info(SelectMode.EXTERNAL, recompute_indices=[15])
    info.req_len_list = torch.tensor([5, 10], dtype=torch.long)
    with pytest.raises(ValueError, match="ambiguous"):
        IndiceSelector.select(info)


def test_external_indices_are_ascending_and_unique():
    torch.manual_seed(0)
    picked = torch.randperm(DOC_END - DOC_START)[:25] + DOC_START
    info = _make_info(SelectMode.EXTERNAL, recompute_indices=picked.tolist())
    indices, _ = IndiceSelector.select(info)
    values = indices.tolist()
    assert values == sorted(values)
    assert len(values) == len(set(values))


# --- ratio <= 0 is full reuse ----------------------------------------------


def test_nonpositive_ratio_recomputes_the_query_only():
    info = _make_info(SelectMode.EXTERNAL, ratio=0.0, recompute_indices=[15, 42])
    indices, lens = IndiceSelector.select(info)
    assert indices.tolist() == _query_indices()
    assert lens.tolist() == [len(_query_indices())]


# --- SelectMode.DEVIATION (CacheBlend) -------------------------------------


def _kv(num_tokens, num_heads=2, head_dim=4):
    return torch.zeros(num_tokens, num_heads * head_dim)


def test_deviation_picks_the_most_deviating_document_tokens():
    total = sum(CHUNK_LENS)
    new_k = _kv(total)
    old_k = _kv(total)
    # Three document tokens deviate strongly, in a known order.
    new_k[55] = 9.0
    new_k[22] = 5.0
    new_k[80] = 1.0
    # A huge deviation outside the document region must be ignored.
    new_k[3] = 100.0
    new_k[102] = 100.0

    info = _make_info(SelectMode.DEVIATION, ratio=3 / (DOC_END - DOC_START))
    indices, _ = IndiceSelector.select(info, new_k=new_k, old_k_layer=old_k)

    values = indices.tolist()
    assert values == [22, 55, 80] + _query_indices()


def test_deviation_budget_follows_the_ratio():
    total = sum(CHUNK_LENS)
    torch.manual_seed(0)
    new_k = torch.randn(total, 8)
    old_k = torch.zeros(total, 8)

    for ratio in (0.1, 0.25, 0.5):
        info = _make_info(SelectMode.DEVIATION, ratio=ratio)
        indices, lens = IndiceSelector.select(info, new_k=new_k, old_k_layer=old_k)
        doc_selected = [i for i in indices.tolist() if DOC_START <= i < DOC_END]
        expected = min(DOC_END - DOC_START, max(1, int((DOC_END - DOC_START) * ratio)))
        assert len(doc_selected) == expected
        assert lens.tolist() == [len(indices)]


def test_deviation_is_zero_when_the_cache_is_exact():
    """Identical K means no deviation anywhere; selection is then arbitrary but valid."""
    total = sum(CHUNK_LENS)
    k = torch.randn(total, 8)
    info = _make_info(SelectMode.DEVIATION, ratio=0.1)
    indices, _ = IndiceSelector.select(info, new_k=k, old_k_layer=k.clone())
    values = indices.tolist()
    assert values == sorted(values)
    assert values[-len(_query_indices()):] == _query_indices()


def test_deviation_requires_both_tensors():
    info = _make_info(SelectMode.DEVIATION, ratio=0.1)
    with pytest.raises(ValueError, match="new_k and old_k_layer"):
        IndiceSelector.select(info)


def test_deviation_rejects_a_length_mismatch():
    info = _make_info(SelectMode.DEVIATION, ratio=0.1)
    with pytest.raises(ValueError, match="matching length"):
        IndiceSelector.select(
            info, new_k=_kv(sum(CHUNK_LENS)), old_k_layer=_kv(sum(CHUNK_LENS) - 1)
        )


def test_deviation_uses_l2_over_all_heads():
    """A token deviating a little in every head beats one spiking in a single head."""
    total = sum(CHUNK_LENS)
    new_k = _kv(total, num_heads=2, head_dim=4)  # 8 features
    old_k = _kv(total, num_heads=2, head_dim=4)
    new_k[20] = torch.full((8,), 1.0)  # l2 = sqrt(8) ~ 2.83
    new_k[30, 0] = 2.0  # l2 = 2.0
    info = _make_info(SelectMode.DEVIATION, ratio=1 / (DOC_END - DOC_START))
    indices, _ = IndiceSelector.select(info, new_k=new_k, old_k_layer=old_k)
    assert indices.tolist() == [20] + _query_indices()


# --- the client and the runtime agree on the index space -------------------


def test_client_indices_survive_the_runtime_selector_unchanged():
    """End-to-end: what the selector emits is what the runtime recomputes.

    Builds a prompt, tokenizes it the way the runtime does, derives the chunk
    boundaries the runtime would derive, runs the real SpecCache selection, and
    checks the runtime honours exactly the document tokens that were chosen.
    """
    from fake_tokenizers import FixedWidthFastTokenizer, WhitespaceFastTokenizer
    from speccache.spec_selector import SpecCacheConfig, SpeculativeTokenSelector
    from speccache.token_align import segment_token_range, tokenize_segments

    segments = ["SYSTEM PROMPT ", "doc one text ", "doc two text ", "doc three ", "QUERY"]
    doc_range = (1, 4)

    spec_tok = WhitespaceFastTokenizer()
    target_tok = FixedWidthFastTokenizer(width=2)
    target_spans = tokenize_segments(target_tok, segments)

    # Chunk boundaries exactly as CacheBlender.split_text_tokens would build them.
    chunk_lens = []
    for seg_idx in range(len(segments)):
        lo, hi = segment_token_range(target_spans, (seg_idx, seg_idx + 1))
        chunk_lens.append(hi - lo)

    torch.manual_seed(0)
    spec_spans = tokenize_segments(spec_tok, segments)
    selector = SpeculativeTokenSelector(
        type("S", (), {"score": lambda self, ids: torch.rand(len(spec_spans))})(),
        spec_tok,
        target_tok,
        SpecCacheConfig(recompute_ratio=0.3),
        device="cpu",
    )
    client_indices = selector.select(segments, doc_range).target_indices
    assert client_indices

    info = _make_info(
        SelectMode.EXTERNAL, ratio=1.0, recompute_indices=client_indices,
        chunk_lens=chunk_lens,
    )
    runtime_indices, lens = IndiceSelector.select(info)

    query_lo, query_hi = segment_token_range(target_spans, (4, 5))
    expected = client_indices + list(range(query_lo, query_hi))
    assert runtime_indices.tolist() == expected
    assert int(lens.sum()) == len(expected)
