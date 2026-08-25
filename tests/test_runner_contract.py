"""Tests for the baselines, the runtime index contract, and harness wiring.

The runtime consumes ``recompute_indices`` under a specific contract
(``IndiceSelector._compute_external``):

  * request-local positions into the separator-stripped token sequence;
  * restricted to the retrieved-document region -- the leading system chunk is
    a true prefix and the trailing query is always recomputed by the runtime;
  * sorted ascending and de-duplicated.

These tests pin that contract down on the client side, where it is produced.
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fake_tokenizers import FixedWidthFastTokenizer, WhitespaceFastTokenizer  # noqa: E402
from speccache.baselines import epic_indices, full_reuse_indices  # noqa: E402
from speccache.speccache_common import BLEND_SEP, SpecCacheEngineBase  # noqa: E402
from speccache.speccache_config import (  # noqa: E402
    BASELINE_CONFIG,
    EXTERNAL_INDEX_BASELINES,
    REUSE_BASELINES,
    SUPPORTED_BASELINES,
)
from speccache.spec_selector import (  # noqa: E402
    SpecCacheConfig,
    SpeculativeTokenSelector,
)
from speccache.token_align import segment_token_range, tokenize_segments  # noqa: E402


SEGMENTS = ["SYSTEM ", "doc one ", "doc two ", "doc three ", "QUERY"]
DOC_RANGE = (1, 4)


# --- the runtime's tokenization contract -----------------------------------


def test_tokenize_segments_matches_split_text_tokens_semantics():
    """`tokenize_segments` must produce the runtime's exact token stream.

    ``CacheBlender.split_text_tokens`` splits the prompt on the separator and
    encodes each part with ``add_special_tokens=False``, concatenating the
    results.  Reproducing that is what makes our indices address the same
    positions the blend path will index.
    """
    tok = WhitespaceFastTokenizer()
    spans = tokenize_segments(tok, SEGMENTS)

    # Exactly what split_text_tokens does.
    expected_ids = []
    expected_locs = [0]
    for part in SEGMENTS:
        part_ids = tok.encode(part, add_special_tokens=False)
        expected_ids.extend(part_ids)
        expected_locs.append(len(expected_ids))

    assert [s.token_id for s in spans] == expected_ids

    # And the chunk boundaries agree with our segment tags.
    for seg_idx in range(len(SEGMENTS)):
        lo, hi = segment_token_range(spans, (seg_idx, seg_idx + 1))
        assert (lo, hi) == (expected_locs[seg_idx], expected_locs[seg_idx + 1])


def test_prompt_joined_on_separator_recovers_the_segments():
    """The runtime rebuilds segments by splitting the prompt on BLEND_SEP."""
    prompt = BLEND_SEP.join(SEGMENTS)
    assert prompt.split(BLEND_SEP) == SEGMENTS
    assert BLEND_SEP not in "".join(SEGMENTS)


# --- EPIC ------------------------------------------------------------------


def test_epic_takes_the_first_n_tokens_of_each_chunk():
    tok = FixedWidthFastTokenizer(width=1)
    spans = tokenize_segments(tok, SEGMENTS)
    out = epic_indices(spans, DOC_RANGE, tokens_per_chunk=3)

    # Each of the 3 doc chunks contributes exactly 3 tokens.
    assert len(out) == 9
    per_chunk = {}
    for i in out:
        per_chunk.setdefault(spans[i].segment, []).append(i)
    assert sorted(per_chunk) == [1, 2, 3]
    for seg, picked in per_chunk.items():
        lo, _ = segment_token_range(spans, (seg, seg + 1))
        assert picked == [lo, lo + 1, lo + 2]


def test_epic_clamps_to_short_chunks():
    tok = WhitespaceFastTokenizer()  # 2 tokens per doc chunk here
    spans = tokenize_segments(tok, SEGMENTS)
    out = epic_indices(spans, DOC_RANGE, tokens_per_chunk=100)
    lo, hi = segment_token_range(spans, DOC_RANGE)
    assert out == list(range(lo, hi))  # everything, but nothing outside


def test_epic_never_leaves_the_document_region():
    tok = FixedWidthFastTokenizer(width=1)
    spans = tokenize_segments(tok, SEGMENTS)
    lo, hi = segment_token_range(spans, DOC_RANGE)
    out = epic_indices(spans, DOC_RANGE, tokens_per_chunk=5)
    assert all(lo <= i < hi for i in out)


def test_epic_zero_tokens_is_full_reuse():
    tok = FixedWidthFastTokenizer(width=1)
    spans = tokenize_segments(tok, SEGMENTS)
    assert epic_indices(spans, DOC_RANGE, tokens_per_chunk=0) == []


def test_full_reuse_selects_nothing():
    assert full_reuse_indices() == []


# --- the index contract, for every external-index baseline -----------------


class _ScriptedScorer:
    def __init__(self, scores):
        self.scores = scores

    def score(self, input_ids):
        return self.scores


def _speccache_indices(seed: int = 0):
    torch.manual_seed(seed)
    spec_tok = WhitespaceFastTokenizer()
    target_tok = FixedWidthFastTokenizer(width=2)
    spans = tokenize_segments(spec_tok, SEGMENTS)
    selector = SpeculativeTokenSelector(
        _ScriptedScorer(torch.rand(len(spans))),
        spec_tok,
        target_tok,
        SpecCacheConfig(recompute_ratio=0.3),
        device="cpu",
    )
    return selector.select(SEGMENTS, DOC_RANGE).target_indices, target_tok


@pytest.mark.parametrize("baseline", EXTERNAL_INDEX_BASELINES)
def test_indices_satisfy_the_runtime_contract(baseline):
    if baseline == "epic":
        target_tok = FixedWidthFastTokenizer(width=2)
        spans = tokenize_segments(target_tok, SEGMENTS)
        indices = epic_indices(spans, DOC_RANGE, tokens_per_chunk=2)
    else:
        indices, target_tok = _speccache_indices()
        spans = tokenize_segments(target_tok, SEGMENTS)

    lo, hi = segment_token_range(spans, DOC_RANGE)
    assert indices, f"{baseline} selected nothing"
    assert indices == sorted(indices), "indices must be ascending"
    assert len(indices) == len(set(indices)), "indices must be unique"
    assert all(lo <= i < hi for i in indices), "indices must stay in the doc region"
    assert all(isinstance(i, int) for i in indices), "indices must be plain ints"


# --- baseline configuration ------------------------------------------------


def test_every_supported_baseline_is_configured():
    for baseline in SUPPORTED_BASELINES:
        assert baseline in BASELINE_CONFIG
        style, start, method = BASELINE_CONFIG[baseline]
        assert isinstance(start, int) and start >= 0
        assert method in ("none", "external", "deviation", "attn")


def test_cacheblend_selects_at_a_later_layer_than_speccache():
    """CacheBlend needs a fully recomputed layer to measure deviation against."""
    _, cb_start, cb_method = BASELINE_CONFIG["cacheblend"]
    _, sc_start, sc_method = BASELINE_CONFIG["speccache"]
    assert cb_method == "deviation" and cb_start >= 1
    assert sc_method == "external" and sc_start == 0


def test_reuse_baselines_exclude_full_recompute():
    assert "fullcomp" not in REUSE_BASELINES
    assert set(REUSE_BASELINES) | {"fullcomp"} == set(SUPPORTED_BASELINES)


# --- engine wiring (no GPU, no SGLang) -------------------------------------


class _FakeEngine:
    def __init__(self):
        self.calls = []

    def generate(self, prompt, params, stream=True, **kwargs):
        self.calls.append({"prompt": prompt, "params": params, **kwargs})
        yield {"text": "answer"}

    def shutdown(self):
        pass


def _engine(baseline="speccache"):
    engine = SpecCacheEngineBase.__new__(SpecCacheEngineBase)
    engine.model_name = "qwen3-8b"
    engine.model_path = "/models/Qwen3-8B"
    engine.context_length = 16000
    engine._model_config = None
    engine.llm = _FakeEngine()
    engine.set_baseline(baseline)
    return engine


def test_build_segments_layout_matches_the_prompt():
    engine = _engine()
    docs = ["Passage:\nA\n\n", "Passage:\nB\n\n"]
    q_prompt = ["Answer the question.\n\n## Question\n", "who?"]
    segments, doc_range = engine.build_segments("SYS", docs, q_prompt)

    assert len(segments) == len(docs) + 2
    assert doc_range == (1, 3)
    assert segments[1:3] == docs
    # The sep-joined prompt and the plain prompt differ only by the separator.
    sep_prompt, _ = engine._build_prompt("SYS", docs, q_prompt, use_sep=True)
    plain_prompt, _ = engine._build_prompt("SYS", docs, q_prompt, use_sep=False)
    assert sep_prompt.replace(BLEND_SEP, "") == plain_prompt
    assert sep_prompt.split(BLEND_SEP) == segments


def test_qwen_template_is_applied_to_the_prefix_and_suffix():
    engine = _engine()
    segments, _ = engine.build_segments("SYS", ["D"], ["Q1", "Q2"])
    assert segments[0].startswith("<|im_start|>system\n")
    assert segments[-1].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert "\n\n## Answer\n" in segments[-1]


def test_set_baseline_rejects_unknown():
    engine = _engine()
    with pytest.raises(ValueError):
        engine.set_baseline("not-a-baseline")


def test_timed_generate_returns_text_and_ttft():
    engine = _engine()
    out = engine._timed_generate("prompt", {"max_new_tokens": 1})
    assert out["text"] == "answer"
    assert out["ttft"] >= 0.0


@pytest.mark.parametrize(
    "baseline,expects_indices,expected_ratio",
    [
        ("fullreuse", False, 0.0),
        ("cacheblend", False, None),
        ("epic", True, 1.0),
        ("speccache", True, 1.0),
    ],
)
def test_blend_args_per_baseline(baseline, expects_indices, expected_ratio):
    from speccache.sglang_speccache_ssd import SpecCachePipelineEngine

    engine = SpecCachePipelineEngine.__new__(SpecCachePipelineEngine)
    engine.model_name = "qwen3-8b"
    engine.spec_config = SpecCacheConfig(recompute_ratio=0.15)
    engine.set_baseline(baseline)

    args = engine._blend_args([3, 1, 2])
    assert args["blend_style"] == "DO_BLEND_FINISH"
    assert args["separator"] == BLEND_SEP
    assert args["is_contextblend"] is False
    assert args["method"] == BASELINE_CONFIG[baseline][2]
    assert args["start"] == BASELINE_CONFIG[baseline][1]

    if expects_indices:
        assert args["recompute_indices"] == [3, 1, 2]
    else:
        assert "recompute_indices" not in args

    if expected_ratio is None:
        assert args["ratio"] == pytest.approx(0.15)
    else:
        assert args["ratio"] == pytest.approx(expected_ratio)


def test_fullreuse_uses_a_nonpositive_ratio():
    """ratio <= 0 is what makes the runtime recompute the query chunk only."""
    from speccache.sglang_speccache_ssd import SpecCachePipelineEngine

    engine = SpecCachePipelineEngine.__new__(SpecCachePipelineEngine)
    engine.spec_config = SpecCacheConfig()
    engine.set_baseline("fullreuse")
    assert engine._blend_args(None)["ratio"] <= 0.0


def test_kvcompute_args_do_not_request_a_digest():
    from speccache.sglang_speccache_ssd import SpecCachePipelineEngine

    engine = SpecCachePipelineEngine.__new__(SpecCachePipelineEngine)
    engine.set_baseline("speccache")
    args = engine._kvcompute_args()
    assert args["blend_style"] == "KVCOMPUTE"
    assert args["is_contextblend"] is False
    assert "digest_ratio" not in args
    assert "critical_layers" not in args


def test_print_final_metrics_format(capsys):
    from speccache.sglang_speccache_ssd import print_final_metrics

    print_final_metrics(
        "Qwen3-8B",
        "hotpotqa",
        "speccache",
        {"metric": [0.5, 0.25], "ttft": [0.2, 0.4]},
        "F1",
    )
    out = capsys.readouterr().out.strip()
    assert out == "Qwen3-8B\thotpotqa\tspeccache\tF1=0.3750\tavg_ttft=0.3000s"


def test_print_final_metrics_empty_is_nan(capsys):
    from speccache.sglang_speccache_ssd import print_final_metrics

    print_final_metrics("M", "d", "b", {"metric": [], "ttft": []}, "F1")
    out = capsys.readouterr().out.strip()
    assert out == "M\td\tb\tF1=nan\tavg_ttft=nan"


def test_cli_defaults_match_qcfuse():
    from speccache.sglang_speccache_ssd import build_arg_parser

    args = build_arg_parser().parse_args([])
    assert args.baseline == "speccache"
    assert args.size == 200
    assert args.dataset == "hotpotqa"
    assert args.model == "qwen3-8b"
    assert args.model_dir == ""
    assert args.cache_dir == "cache/speccache"


def test_cli_accepts_the_qcfuse_invocation_shape():
    from speccache.sglang_speccache_ssd import build_arg_parser

    args = build_arg_parser().parse_args(
        [
            "--model", "qwen3-8b",
            "--model_dir", "models",
            "--data_dir", "data",
            "--dataset", "hotpotqa",
            "--baseline", "fullcomp",
            "--size", "200",
            "--cache_dir", "cache/speccache",
        ]
    )
    assert args.baseline == "fullcomp"
    assert args.data_dir == "data"
    assert args.size == 200


# --- KV cache identity validation ------------------------------------------


def _pipeline_engine(baseline="speccache", tokenizer=None):
    from speccache.sglang_speccache_ssd import SpecCachePipelineEngine

    engine = SpecCachePipelineEngine.__new__(SpecCachePipelineEngine)
    engine.model_name = "qwen3-8b"
    engine.model_path = "/models/Qwen3-8B"
    engine.spec_config = SpecCacheConfig()
    engine._target_tokenizer = tokenizer or FixedWidthFastTokenizer(width=1)
    engine.set_baseline(baseline)
    return engine


def _write_cache(tmp_path, num_tokens, fmt=None):
    import json

    from speccache.sglang_speccache_ssd import PACKED_KV_FORMAT

    (tmp_path / "kv_packed.bin").write_bytes(b"\0")
    (tmp_path / "kv_packed_meta.json").write_text(
        json.dumps(
            {
                "format": fmt or PACKED_KV_FORMAT,
                "num_layers": 1,
                "layers": {
                    "0": {
                        "k": {"offset": 0, "nbytes": 1, "shape": [num_tokens, 8], "dtype": "BF16"},
                        "v": {"offset": 1, "nbytes": 1, "shape": [num_tokens, 8], "dtype": "BF16"},
                    }
                },
            }
        )
    )
    return str(tmp_path)


def _sample(path):
    from speccache.sglang_speccache_ssd import SpecSample

    return SpecSample(
        idx=0,
        segments=SEGMENTS,
        doc_segment_range=DOC_RANGE,
        sample_dir_chunk=path,
    )


def test_cache_length_mismatch_is_rejected(tmp_path):
    """A cache built from a different prompt must not be silently reused."""
    engine = _pipeline_engine()
    expected = len(tokenize_segments(engine._target_tokenizer, SEGMENTS))
    path = _write_cache(tmp_path, expected + 7)
    with pytest.raises(RuntimeError, match="KV cache length mismatch"):
        engine.verify_cache_length(_sample(path))


def test_cache_length_match_is_accepted(tmp_path):
    engine = _pipeline_engine()
    expected = len(tokenize_segments(engine._target_tokenizer, SEGMENTS))
    path = _write_cache(tmp_path, expected)
    engine.verify_cache_length(_sample(path))  # must not raise


def test_missing_cache_is_not_an_error(tmp_path):
    engine = _pipeline_engine()
    engine.verify_cache_length(_sample(str(tmp_path)))  # nothing to check


def test_cache_with_wrong_format_is_not_recognized(tmp_path):
    from speccache.sglang_speccache_ssd import SpecCachePipelineEngine

    path = _write_cache(tmp_path, 10, fmt="some_other_format_v9")
    assert SpecCachePipelineEngine._has_chunk_cache(path) is False


def test_token_alignment_mismatch_is_rejected(tmp_path):
    """A runner/engine tokenizer disagreement must abort, not mis-index."""
    engine = _pipeline_engine()
    expected = len(tokenize_segments(engine._target_tokenizer, SEGMENTS))
    with pytest.raises(RuntimeError, match="token index space mismatch"):
        engine.verify_token_alignment(_sample(str(tmp_path)), expected + 3)
    engine.verify_token_alignment(_sample(str(tmp_path)), expected)  # matching is fine


# --- per-sample logging (QCFuse-compatible) --------------------------------


def _log_engine(baseline="speccache"):
    from speccache.sglang_speccache_ssd import SpecCachePipelineEngine

    engine = SpecCachePipelineEngine.__new__(SpecCachePipelineEngine)
    engine.model_name = "qwen3-8b"
    engine.spec_config = SpecCacheConfig()
    engine.log_samples = True
    engine.set_baseline(baseline)
    return engine


def _log_sample():
    from speccache.sglang_speccache_ssd import SpecSample

    return SpecSample(idx=7, answers=["Asian Man Records"], segments=SEGMENTS)


def test_sample_record_matches_qcfuse_field_names(capsys):
    """A script parsing QCFuse's per-sample lines must parse ours unchanged."""
    import json

    engine = _log_engine()
    bucket = {"ttft": [], "metric": []}
    engine._append_result(
        bucket,
        {"text": "Asian Man Records", "ttft": 0.25},
        _log_sample(),
        "hotpotqa",
    )
    line = capsys.readouterr().out.strip()
    assert line.startswith("SAMPLE_RESULT\t")

    record = json.loads(line.split("\t", 1)[1])
    # Exactly the keys QCFuse's logging emits.
    for key in (
        "sample_idx", "model", "dataset", "baseline",
        "metric", "score", "ttft_seconds", "prediction", "answers",
    ):
        assert key in record, key
    assert record["sample_idx"] == 7
    assert record["dataset"] == "hotpotqa"
    assert record["baseline"] == "speccache"
    assert record["metric"] == "F1"
    assert record["ttft_seconds"] == 0.25
    assert record["answers"] == ["Asian Man Records"]
    assert record["score"] > 0


def test_sample_record_carries_speccache_extras(capsys):
    import json

    engine = _log_engine()
    engine._append_result(
        {"ttft": [], "metric": []},
        {"text": "x", "ttft": 0.1},
        _log_sample(),
        "hotpotqa",
        extra={"realized_ratio": 0.152, "num_recompute_tokens": 431},
    )
    record = json.loads(capsys.readouterr().out.strip().split("\t", 1)[1])
    assert record["realized_ratio"] == 0.152
    assert record["num_recompute_tokens"] == 431


def test_sample_logging_is_off_by_default(capsys):
    engine = _log_engine()
    engine.log_samples = False
    engine._append_result(
        {"ttft": [], "metric": []},
        {"text": "x", "ttft": 0.1},
        _log_sample(),
        "hotpotqa",
    )
    assert capsys.readouterr().out == ""


def test_sample_record_survives_non_ascii(capsys):
    import json

    from speccache.sglang_speccache_ssd import SpecSample

    engine = _log_engine()
    sample = SpecSample(idx=0, answers=["北京"], segments=SEGMENTS)
    engine._append_result(
        {"ttft": [], "metric": []},
        {"text": "北京", "ttft": 0.1},
        sample,
        "hotpotqa",
    )
    record = json.loads(capsys.readouterr().out.strip().split("\t", 1)[1])
    assert record["answers"] == ["北京"]
    assert record["prediction"] == "北京"


# --- --dry_run -------------------------------------------------------------


def _dry_engine(monkeypatch, baseline="speccache"):
    import torch

    from speccache.sglang_speccache_ssd import SpecCachePipelineEngine

    engine = SpecCachePipelineEngine.__new__(SpecCachePipelineEngine)
    engine.model_name = "qwen3-8b"
    engine.model_path = "/models/Qwen3-8B"
    engine.context_length = 16000
    engine.cache_dir = "cache/x"
    engine.epic_tokens = 4
    engine.spec_device = "cpu"
    engine.log_samples = False
    engine.llm = None
    engine._model_config = None
    engine._selector = None
    engine.spec_config = SpecCacheConfig(recompute_ratio=0.2)
    engine.set_baseline(baseline)

    spec_tok = FixedWidthFastTokenizer(width=4)
    target_tok = FixedWidthFastTokenizer(width=4, vocab_base=9000)
    target_tok.decode = lambda ids, **kw: "tok"
    engine._target_tokenizer = target_tok
    engine._spec_tokenizer = spec_tok

    class _Scorer:
        def score(self, ids):
            torch.manual_seed(0)
            return torch.rand(int(ids.numel()))

    engine._scorer = _Scorer()
    return engine


def _fake_dataset():
    return [
        {
            "input": "who founded it?",
            "context": ["passage one text " * 20, "passage two text " * 20],
            "answers": ["someone"],
        }
    ]


def test_dry_run_reports_and_validates(monkeypatch, capsys):
    from speccache.sglang_speccache_ssd import run_dry

    engine = _dry_engine(monkeypatch)
    run_dry(engine, _fake_dataset(), "hotpotqa")

    err = capsys.readouterr().err
    assert "DRY RUN" in err
    assert "chunks" in err and "target tokens" in err
    assert "document region" in err
    assert "realized ratio" in err
    assert "DRY RUN OK" in err


def test_dry_run_needs_no_engine(monkeypatch):
    """The whole point: no sgl.Engine is constructed."""
    from speccache.sglang_speccache_ssd import run_dry

    engine = _dry_engine(monkeypatch)
    assert engine.llm is None
    run_dry(engine, _fake_dataset(), "hotpotqa")
    assert engine.llm is None


def test_dry_run_handles_runtime_side_baselines(monkeypatch, capsys):
    from speccache.sglang_speccache_ssd import run_dry

    engine = _dry_engine(monkeypatch, baseline="cacheblend")
    run_dry(engine, _fake_dataset(), "hotpotqa")
    assert "decided inside the runtime" in capsys.readouterr().err
