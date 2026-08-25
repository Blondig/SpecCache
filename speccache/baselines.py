"""Static recompute-index policies used as SpecCache baselines.

These need no model at all: the token set is a function of the chunk layout, so
it is built client-side and passed to the runtime through the same
``recompute_indices`` channel SpecCache uses (``SelectMode.EXTERNAL``).  Sharing
the channel keeps the comparison controlled -- the only thing that differs
between EPIC and SpecCache is *which* tokens get chosen.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

from speccache.token_align import CharSpan


def epic_indices(
    target_spans: Sequence[CharSpan],
    doc_segment_range: Tuple[int, int],
    tokens_per_chunk: int,
) -> List[int]:
    """EPIC (Hu et al., 2025): recompute the first N tokens of every chunk.

    Args:
        target_spans: the target tokenization of the assembled prompt, tagged
            with segment (chunk) indices.
        doc_segment_range: inclusive-exclusive range of document segments.
        tokens_per_chunk: N, the fixed prefix length per chunk.

    Returns:
        Sorted token indices in the target index space.
    """
    if tokens_per_chunk <= 0:
        return []

    lo_seg, hi_seg = int(doc_segment_range[0]), int(doc_segment_range[1])
    taken: dict = {}
    selected: List[int] = []
    for idx, span in enumerate(target_spans):
        if not lo_seg <= span.segment < hi_seg:
            continue
        count = taken.get(span.segment, 0)
        if count < tokens_per_chunk:
            selected.append(idx)
            taken[span.segment] = count + 1
    return selected


def random_indices(
    target_spans: Sequence[CharSpan],
    doc_segment_range: Tuple[int, int],
    ratio: float,
    seed: int = 0,
) -> List[int]:
    """Diagnostic control: recompute a uniformly random subset of the documents.

    This is the line any learned selector must beat. It costs nothing to run
    and it separates two very different failure modes:

      * a selector scoring *below* random is actively picking the wrong tokens;
      * a selector scoring *at* random means its signal carries no information;
      * either of those scoring *below full reuse* points at the plumbing
        rather than the signal, since recomputing a token can only move its KV
        closer to what full recomputation would produce.
    """
    import random

    lo_seg, hi_seg = int(doc_segment_range[0]), int(doc_segment_range[1])
    candidates = [
        idx
        for idx, span in enumerate(target_spans)
        if lo_seg <= span.segment < hi_seg
    ]
    if not candidates or ratio <= 0:
        return []
    budget = min(len(candidates), math.ceil(ratio * len(candidates)))
    rng = random.Random(seed)
    return sorted(rng.sample(candidates, budget))


def full_reuse_indices() -> List[int]:
    """Full KV reuse (Gim et al., 2024): recompute nothing in the documents.

    The runtime still recomputes the trailing user query, which every selective
    method does -- without it the query would have no KV at all.
    """
    return []


__all__ = ["epic_indices", "full_reuse_indices", "random_indices"]
