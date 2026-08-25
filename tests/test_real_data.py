"""Integration smoke tests over the real LongBench/RULER JSONL files.

These exercise the whole client-side path -- dataset loading, prompt assembly,
segment tokenization, importance scoring, span completion, cross-tokenizer
alignment -- on genuine ~10K-token RAG prompts.  No GPU and no model weights
are required: the speculative model is replaced by a scripted scorer, and the
tokenizers by deterministic synthetic ones.

Skipped automatically when the data directory has not been populated.
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fake_tokenizers import FixedWidthFastTokenizer, WhitespaceFastTokenizer  # noqa: E402
from speccache.baselines import epic_indices  # noqa: E402
from speccache.speccache_common import BLEND_SEP, SpecCacheEngineBase  # noqa: E402
from speccache.spec_selector import (  # noqa: E402
    SpecCacheConfig,
    SpeculativeTokenSelector,
)
from speccache.token_align import segment_token_range, tokenize_segments  # noqa: E402
from speccache.utils import (  # noqa: E402
    build_prompt_for_dataset,
    evaluate_sample,
    get_max_new_tokens,
    get_metric_name,
    get_system_prompt,
    load_dataset,
)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
DATASETS = ["hotpotqa", "2wikimqa", "musique", "ruler_mq", "ruler_mv", "ruler_vt"]


def _dataset_path(name):
    return os.path.join(DATA_DIR, f"{name}.jsonl")


def _available(name):
    return os.path.exists(_dataset_path(name))


def _load_head(name, n=3):
    return load_dataset(_dataset_path(name))[:n]


def _engine():
    engine = SpecCacheEngineBase.__new__(SpecCacheEngineBase)
    engine.model_name = "qwen3-8b"
    engine.model_path = "/models/Qwen3-8B"
    engine.context_length = 16000
    engine._model_config = None
    engine.llm = None
    engine.set_baseline("speccache")
    return engine


pytestmark = pytest.mark.skipif(
    not _available("hotpotqa"), reason="evaluation data not present in data/"
)


@pytest.mark.parametrize("dataset", DATASETS)
def test_prompt_assembly_on_real_records(dataset):
    if not _available(dataset):
        pytest.skip(f"{dataset}.jsonl not present")

    engine = _engine()
    system_prompt = get_system_prompt(dataset)
    for example in _load_head(dataset):
        docs, q_prompt = build_prompt_for_dataset(example, dataset)
        assert docs, "every sample must carry retrieved passages"
        assert len(q_prompt) == 2

        segments, doc_range = engine.build_segments(system_prompt, docs, q_prompt)
        assert len(segments) == len(docs) + 2
        assert doc_range == (1, 1 + len(docs))

        # LongBench is capped at 20 chunks; RULER ships exactly 20.
        assert len(docs) <= 20

        prompt = BLEND_SEP.join(segments)
        assert prompt.split(BLEND_SEP) == segments
        # The separator must never appear inside real passage text, or the
        # runtime would split a chunk in the middle.
        assert BLEND_SEP not in "".join(segments)


@pytest.mark.parametrize("dataset", DATASETS)
def test_metric_and_decode_settings_resolve(dataset):
    if not _available(dataset):
        pytest.skip(f"{dataset}.jsonl not present")
    assert get_metric_name(dataset) in ("F1", "sm")
    assert get_max_new_tokens(dataset) > 0
    example = _load_head(dataset, 1)[0]
    answers = example.get("answers", [])
    if isinstance(answers, str):
        answers = [answers]
    assert answers, "samples must carry reference answers"
    # A perfect prediction must score above an empty one.
    assert evaluate_sample(answers[0], answers, dataset) > evaluate_sample(
        "", answers, dataset
    )


def test_selection_on_a_real_long_prompt_respects_the_document_region():
    engine = _engine()
    dataset = "hotpotqa"
    system_prompt = get_system_prompt(dataset)
    example = _load_head(dataset, 1)[0]
    docs, q_prompt = build_prompt_for_dataset(example, dataset)
    segments, doc_range = engine.build_segments(system_prompt, docs, q_prompt)

    spec_tok = WhitespaceFastTokenizer()
    target_tok = FixedWidthFastTokenizer(width=4)

    spec_spans = tokenize_segments(spec_tok, segments)
    target_spans = tokenize_segments(target_tok, segments)
    assert len(spec_spans) > 500, "expected a long RAG prompt"

    torch.manual_seed(0)
    selector = SpeculativeTokenSelector(
        type("S", (), {"score": lambda self, ids: torch.rand(len(spec_spans))})(),
        spec_tok,
        target_tok,
        SpecCacheConfig(recompute_ratio=0.15),
        device="cpu",
    )
    result = selector.select(segments, doc_range)

    lo, hi = segment_token_range(target_spans, doc_range)
    assert result.target_indices
    assert all(lo <= i < hi for i in result.target_indices)
    assert result.target_indices == sorted(set(result.target_indices))
    assert result.num_target_candidates == hi - lo
    # The realized ratio must stay in a sane band around rho: alignment to a
    # coarser target tokenizer can only inflate it, and the budget caps growth.
    assert 0.05 <= result.realized_ratio <= 0.6


def test_epic_on_a_real_prompt_covers_every_chunk():
    engine = _engine()
    dataset = "hotpotqa"
    example = _load_head(dataset, 1)[0]
    docs, q_prompt = build_prompt_for_dataset(example, dataset)
    segments, doc_range = engine.build_segments(
        get_system_prompt(dataset), docs, q_prompt
    )

    target_tok = FixedWidthFastTokenizer(width=4)
    spans = tokenize_segments(target_tok, segments)
    indices = epic_indices(spans, doc_range, tokens_per_chunk=16)

    chunks_hit = {spans[i].segment for i in indices}
    assert chunks_hit == set(range(doc_range[0], doc_range[1]))
    assert len(indices) == 16 * len(docs)


def test_speccache_and_epic_disagree_on_real_data():
    """The two policies must actually select different tokens."""
    engine = _engine()
    dataset = "musique" if _available("musique") else "hotpotqa"
    example = _load_head(dataset, 1)[0]
    docs, q_prompt = build_prompt_for_dataset(example, dataset)
    segments, doc_range = engine.build_segments(
        get_system_prompt(dataset), docs, q_prompt
    )

    spec_tok = WhitespaceFastTokenizer()
    target_tok = FixedWidthFastTokenizer(width=4)
    spec_spans = tokenize_segments(spec_tok, segments)
    target_spans = tokenize_segments(target_tok, segments)

    torch.manual_seed(7)
    scores = torch.rand(len(spec_spans))
    selector = SpeculativeTokenSelector(
        type("S", (), {"score": lambda self, ids: scores})(),
        spec_tok,
        target_tok,
        SpecCacheConfig(recompute_ratio=0.15),
        device="cpu",
    )
    spec_indices = set(selector.select(segments, doc_range).target_indices)
    epic = set(epic_indices(target_spans, doc_range, tokens_per_chunk=16))

    assert spec_indices != epic
    overlap = len(spec_indices & epic) / max(1, len(epic))
    assert overlap < 0.9, "a positional policy should not match a learned one"
