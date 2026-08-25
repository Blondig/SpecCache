# Third-party components

This repository contains an independent implementation of the method described
in *SpecCache: Speculative KV Cache Reuse for Efficient RAG Serving*
(Wen et al., ACL 2026, <https://aclanthology.org/2026.acl-long.859/>). The
authors published no code; nothing here is derived from theirs.

The MIT license in `LICENSE` covers the code in this repository. It does **not**
cover the components below, which are not redistributed here and must be
obtained from their own sources.

## SGLang

The runtime this builds on is [SGLang](https://github.com/sgl-project/sglang)
v0.5.4, Apache License 2.0. Not redistributed — `scripts/install.sh` expects a
local checkout.

## QCFuse

The KV cache pool, SSD streaming, positional recovery and sparse reconstruction
attention come from QCFuse ([arXiv:2606.05875](https://arxiv.org/abs/2606.05875)),
itself a modification of SGLang. Not redistributed here.

`srt_overlay/` contains eight files that originate in QCFuse/SGLang and carry
this project's modifications. They ship so the changes can be reviewed and
applied; `patches/speccache_runtime.diff` shows exactly what was changed, and
`srt_overlay/BASE_VERSIONS.json` records the checksums of the QCFuse files they
were built against. Their upstream licenses govern the parts not authored here.

## Evaluation data

`data/eval_data.zip` is derived from
[LongBench](https://github.com/THUDM/LongBench) (MIT) and
[RULER](https://github.com/NVIDIA/RULER) (Apache-2.0), repackaged unchanged from
QCFuse's evaluation archive so both systems see identical inputs.
