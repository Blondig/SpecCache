"""Unit tests for cross-tokenizer alignment (paper Sec. 2.4, Eq. 7)."""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from fake_tokenizers import (  # noqa: E402
    FixedWidthFastTokenizer,
    SlowCharTokenizer,
    WhitespaceFastTokenizer,
)
from speccache.token_align import (  # noqa: E402
    build_alignment,
    char_region_to_token_range,
    segment_char_region,
    segment_token_range,
    tokenize_segments,
)


SEGMENTS = ["sys", "docA", "docBB", "query"]


def test_tokenize_segments_offsets_are_global_and_contiguous():
    tok = FixedWidthFastTokenizer(width=1)
    spans = tokenize_segments(tok, SEGMENTS)

    joined = "".join(SEGMENTS)
    assert len(spans) == len(joined)
    # Character spans tile the joined string exactly, in order.
    assert [s.start for s in spans] == list(range(len(joined)))
    assert [s.end for s in spans] == list(range(1, len(joined) + 1))


def test_tokenize_segments_tags_segment_index():
    tok = FixedWidthFastTokenizer(width=1)
    spans = tokenize_segments(tok, SEGMENTS)
    counts = {}
    for span in spans:
        counts[span.segment] = counts.get(span.segment, 0) + 1
    assert counts == {0: 3, 1: 4, 2: 5, 3: 5}


def test_tokenize_segments_skips_empty_segments():
    tok = FixedWidthFastTokenizer(width=2)
    spans = tokenize_segments(tok, ["ab", "", "cd"])
    assert [s.segment for s in spans] == [0, 2]
    assert [(s.start, s.end) for s in spans] == [(0, 2), (2, 4)]


def test_segment_token_range_is_exact():
    tok = FixedWidthFastTokenizer(width=2)
    spans = tokenize_segments(tok, SEGMENTS)
    # "sys" -> 2 tokens, "docA" -> 2, "docBB" -> 3, "query" -> 3
    assert segment_token_range(spans, (1, 3)) == (2, 7)
    assert segment_token_range(spans, (0, 1)) == (0, 2)
    assert segment_token_range(spans, (3, 4)) == (7, 10)


def test_segment_token_range_empty_range():
    tok = FixedWidthFastTokenizer(width=1)
    spans = tokenize_segments(tok, SEGMENTS)
    assert segment_token_range(spans, (2, 2)) == (0, 0)


def test_segment_char_region():
    assert segment_char_region(SEGMENTS, (1, 3)) == (3, 12)
    assert segment_char_region(SEGMENTS, (0, 4)) == (0, 17)
    assert segment_char_region(SEGMENTS, (2, 2)) == (0, 0)


def test_char_region_to_token_range_matches_segment_range():
    tok = FixedWidthFastTokenizer(width=1)
    spans = tokenize_segments(tok, SEGMENTS)
    char_region = segment_char_region(SEGMENTS, (1, 3))
    assert char_region_to_token_range(spans, char_region) == segment_token_range(
        spans, (1, 3)
    )


# --- Eq. (7) ---------------------------------------------------------------


def test_alignment_identity_for_same_tokenizer():
    tok = FixedWidthFastTokenizer(width=1)
    spans = tokenize_segments(tok, SEGMENTS)
    picked = [0, 4, 9]
    assert build_alignment(spans, spans, picked) == picked


def test_alignment_expands_coarse_spec_token_to_all_target_subtokens():
    """One 2-char speculative token must select both 1-char target tokens."""
    spec = tokenize_segments(FixedWidthFastTokenizer(width=2), ["abcdef"])
    target = tokenize_segments(FixedWidthFastTokenizer(width=1, vocab_base=9000), ["abcdef"])

    # spec token 1 covers characters [2, 4)
    assert (spec[1].start, spec[1].end) == (2, 4)
    assert build_alignment(spec, target, [1]) == [2, 3]


def test_alignment_expands_partial_overlap_to_whole_target_token():
    """A finer speculative token still pulls in the whole coarser target token."""
    spec = tokenize_segments(FixedWidthFastTokenizer(width=1), ["abcdef"])
    target = tokenize_segments(FixedWidthFastTokenizer(width=3, vocab_base=9000), ["abcdef"])

    # spec token 1 covers [1, 2) which lies inside target token 0 = [0, 3).
    assert build_alignment(spec, target, [1]) == [0]
    # A selection straddling the boundary picks up both target tokens.
    assert build_alignment(spec, target, [2, 3]) == [0, 1]


def test_alignment_is_sorted_and_deduplicated():
    spec = tokenize_segments(FixedWidthFastTokenizer(width=1), ["abcdef"])
    target = tokenize_segments(FixedWidthFastTokenizer(width=2, vocab_base=9000), ["abcdef"])
    # spec tokens 4, 0, 1 -> target tokens 2, 0, 0
    out = build_alignment(spec, target, [4, 0, 1])
    assert out == [0, 2]


def test_alignment_across_segments_respects_boundaries():
    segments = ["aaa", "bbbb", "cc"]
    spec = tokenize_segments(WhitespaceFastTokenizer(), segments)
    target = tokenize_segments(FixedWidthFastTokenizer(width=1), segments)
    # The whitespace tokenizer makes one token per segment here (no spaces).
    assert len(spec) == 3
    # Selecting the middle segment's single spec token yields exactly its
    # 4 target characters, which are target indices 3..6.
    assert build_alignment(spec, target, [1]) == [3, 4, 5, 6]


def test_alignment_empty_selection():
    tok = FixedWidthFastTokenizer(width=1)
    spans = tokenize_segments(tok, SEGMENTS)
    assert build_alignment(spans, spans, []) == []


def test_alignment_rejects_out_of_range_index():
    tok = FixedWidthFastTokenizer(width=1)
    spans = tokenize_segments(tok, ["abc"])
    with pytest.raises(IndexError):
        build_alignment(spans, spans, [99])


def test_alignment_is_a_superset_covering_all_selected_characters():
    """Property: every character of a selected spec token is covered."""
    segments = ["The Bruce Lee Band ", "releases of Mike Park ", "Asian Man Records"]
    spec = tokenize_segments(WhitespaceFastTokenizer(), segments)
    target = tokenize_segments(FixedWidthFastTokenizer(width=3), segments)

    picked = [2, 5, 9]
    out = build_alignment(spec, target, picked)

    covered = set()
    for j in out:
        covered.update(range(target[j].start, target[j].end))
    for i in picked:
        assert set(range(spec[i].start, spec[i].end)).issubset(covered)


def test_slow_tokenizer_fallback_produces_usable_offsets():
    spans = tokenize_segments(SlowCharTokenizer(), ["abc", "de"])
    assert [(s.start, s.end) for s in spans] == [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
    assert [s.segment for s in spans] == [0, 0, 0, 1, 1]
