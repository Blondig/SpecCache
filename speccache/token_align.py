"""Cross-tokenizer alignment for SpecCache (paper Sec. 2.4, Eq. 7).

The speculative and target models generally use different tokenizers, so a
token selected by the speculative model may cover several target sub-tokens (or
part of one).  SpecCache resolves this by aligning both token sequences through
the *shared original input*: every token is tagged with its character span in
the assembled prompt, and a selected speculative token expands to **all** target
tokens whose character span it touches.

    Psi(x^s_i) = { x^t_j : span(x^t_j) ∩ span(x^s_i) != {} }
    T = ⋃_{x^s_i ∈ T^s} Psi(x^s_i)                                     (Eq. 7)

Expanding to every overlapping sub-token is what prevents partial updates: once
a text segment is selected, all target tokens representing it are recomputed.

Segment-wise tokenization
-------------------------
The serving runtime splits the prompt on ``BLEND_SEP`` and tokenizes each
segment independently with ``add_special_tokens=False``
(``CacheBlender.split_text_tokens``).  :func:`tokenize_segments` reproduces that
exactly, so the indices produced here address the same token positions the
runtime will see.  A useful consequence: no token ever straddles a chunk
boundary, so chunk membership is exact rather than inferred.
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class CharSpan:
    """One token together with its character span in the assembled prompt."""

    token_id: int
    start: int  # inclusive character offset
    end: int  # exclusive character offset
    segment: int  # index of the prompt segment this token came from


def _offsets_for_segment(tokenizer, text: str) -> List[Tuple[int, int, int]]:
    """Tokenize one segment and return ``(token_id, char_start, char_end)``.

    Uses the fast-tokenizer offset mapping when available and falls back to an
    incremental-decode reconstruction otherwise.
    """
    if text == "":
        return []

    if getattr(tokenizer, "is_fast", False):
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        ids = encoded["input_ids"]
        offsets = encoded["offset_mapping"]
        return [
            (int(tok), int(span[0]), int(span[1])) for tok, span in zip(ids, offsets)
        ]

    # Slow-tokenizer fallback: decode growing prefixes and diff the lengths.
    # Sub-optimal but only used for tokenizers without offset support.
    ids = tokenizer.encode(text, add_special_tokens=False)
    spans: List[Tuple[int, int, int]] = []
    prev_len = 0
    for i, tok in enumerate(ids):
        decoded = tokenizer.decode(ids[: i + 1], skip_special_tokens=False)
        cur_len = len(decoded)
        start = min(prev_len, len(text))
        end = min(max(cur_len, start), len(text))
        spans.append((int(tok), start, end))
        prev_len = cur_len
    return spans


def tokenize_segments(tokenizer, segments: Sequence[str]) -> List[CharSpan]:
    """Tokenize each prompt segment independently, tagged with global offsets.

    Mirrors ``CacheBlender.split_text_tokens``: every segment is encoded with
    ``add_special_tokens=False`` and the results are concatenated, so the
    returned list is positionally identical to the runtime's token stream.
    """
    spans: List[CharSpan] = []
    char_offset = 0
    for seg_idx, segment in enumerate(segments):
        for token_id, start, end in _offsets_for_segment(tokenizer, segment):
            spans.append(
                CharSpan(
                    token_id=token_id,
                    start=char_offset + start,
                    end=char_offset + end,
                    segment=seg_idx,
                )
            )
        char_offset += len(segment)
    return spans


def segment_token_range(
    spans: Sequence[CharSpan], segment_range: Tuple[int, int]
) -> Tuple[int, int]:
    """Return the inclusive-exclusive token range covering a segment range.

    Because segments are tokenized independently this is exact -- there is no
    token shared between two segments.
    """
    lo_seg, hi_seg = int(segment_range[0]), int(segment_range[1])
    start = None
    end = 0
    for idx, span in enumerate(spans):
        if lo_seg <= span.segment < hi_seg:
            if start is None:
                start = idx
            end = idx + 1
    if start is None:
        return (0, 0)
    return (start, end)


def segment_char_region(
    segments: Sequence[str], segment_range: Tuple[int, int]
) -> Tuple[int, int]:
    """Character span covered by ``segments[lo:hi]`` in the joined prompt."""
    lo_seg, hi_seg = int(segment_range[0]), int(segment_range[1])
    lo_seg = max(0, lo_seg)
    hi_seg = min(len(segments), hi_seg)
    if hi_seg <= lo_seg:
        return (0, 0)
    start = sum(len(s) for s in segments[:lo_seg])
    end = start + sum(len(s) for s in segments[lo_seg:hi_seg])
    return (start, end)


def char_region_to_token_range(
    spans: Sequence[CharSpan], char_region: Tuple[int, int]
) -> Tuple[int, int]:
    """Inclusive-exclusive token range fully contained in a character region."""
    lo_char, hi_char = int(char_region[0]), int(char_region[1])
    start = None
    end = 0
    for idx, span in enumerate(spans):
        if span.start >= lo_char and span.end <= hi_char and span.end > span.start:
            if start is None:
                start = idx
            end = idx + 1
    if start is None:
        return (0, 0)
    return (start, end)


def _merge_intervals(intervals: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Merge overlapping/adjacent half-open intervals; input need not be sorted."""
    if not intervals:
        return []
    intervals = sorted(intervals)
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def build_alignment_map(
    spec_spans: Sequence[CharSpan],
    target_spans: Sequence[CharSpan],
    spec_indices: Sequence[int],
) -> Dict[int, List[int]]:
    """Per-token form of Eq. (7): the target image Psi(x^s_i) of each selection.

    Same overlap rule as :func:`build_alignment`, but the images are kept
    separate instead of unioned, so a caller can add selections one at a time
    (e.g. to fit a budget measured in target tokens).
    """
    if not spec_indices or not target_spans:
        return {}

    n_spec = len(spec_spans)
    starts = [span.start for span in target_spans]
    images: Dict[int, List[int]] = {}

    for raw in spec_indices:
        i = int(raw)
        if not 0 <= i < n_spec:
            raise IndexError(f"speculative index {i} out of range [0, {n_spec})")
        span = spec_spans[i]
        lo = span.start
        hi = span.end if span.end > span.start else span.start + 1

        pos = bisect.bisect_right(starts, lo) - 1
        if pos < 0:
            pos = 0
        image: List[int] = []
        for j in range(pos, len(target_spans)):
            tspan = target_spans[j]
            if tspan.start >= hi:
                break
            width_end = tspan.end if tspan.end > tspan.start else tspan.start + 1
            if width_end > lo:
                image.append(j)
        images[i] = image

    return images


def build_alignment(
    spec_spans: Sequence[CharSpan],
    target_spans: Sequence[CharSpan],
    spec_indices: Sequence[int],
) -> List[int]:
    """Eq. (7): map selected speculative token indices to target token indices.

    A target token is selected when its character span overlaps the character
    span of any selected speculative token.  Zero-width speculative spans (some
    tokenizers emit them for control tokens) select the target token that
    contains that character position, if any.

    Args:
        spec_spans: tokenization of the prompt under the speculative tokenizer.
        target_spans: tokenization of the same prompt under the target tokenizer.
        spec_indices: selected indices into ``spec_spans``.

    Returns:
        Sorted, de-duplicated target token indices.
    """
    if not spec_indices or not target_spans:
        return []

    n_spec = len(spec_spans)
    raw: List[Tuple[int, int]] = []
    for idx in spec_indices:
        i = int(idx)
        if not 0 <= i < n_spec:
            raise IndexError(f"speculative index {i} out of range [0, {n_spec})")
        span = spec_spans[i]
        if span.end > span.start:
            raw.append((span.start, span.end))
        else:
            # Zero-width: probe the single character position.
            raw.append((span.start, span.start + 1))

    intervals = _merge_intervals(raw)

    # target_spans is ordered by character position (segments are concatenated
    # in order), so the starts are non-decreasing and binary search is valid.
    starts = [span.start for span in target_spans]

    selected: List[int] = []
    seen = set()
    for lo, hi in intervals:
        # First target token that could overlap: the one starting at or before
        # `lo`.  Step back a little to catch a token that starts earlier but
        # extends into the interval.
        pos = bisect.bisect_right(starts, lo) - 1
        if pos < 0:
            pos = 0
        for j in range(pos, len(target_spans)):
            span = target_spans[j]
            if span.start >= hi:
                break
            width_end = span.end if span.end > span.start else span.start + 1
            if width_end > lo and j not in seen:
                seen.add(j)
                selected.append(j)

    selected.sort()
    return selected


__all__ = [
    "CharSpan",
    "build_alignment",
    "build_alignment_map",
    "char_region_to_token_range",
    "segment_char_region",
    "segment_token_range",
    "tokenize_segments",
]
