# SpecCache: Speculative KV Cache Reuse for Efficient RAG Serving

A from-scratch implementation of [**SpecCache**](https://aclanthology.org/2026.acl-long.859/)
(Wen, Zhang, Chen et al., ACL 2026), built on the SGLang blend runtime so its
inputs, outputs, and TTFT measurements line up **exactly** with
[QCFuse](../QCFuse). The paper ships no code; everything here is written from
the paper text.

SpecCache uses a lightweight **speculative model's deep-layer hidden-state
norms** as a proxy for which tokens the target model most needs to recompute
when reusing a precomputed KV cache. The insight is that KV deviation is
pronounced in deep layers, deep features are too expensive to extract from the
target model, and a small model's deep features agree with the target's about
*which tokens matter*.

## Why it is built this way

To test the idea against QCFuse you need one variable to change and everything
else to stay fixed. So SpecCache reuses QCFuse's SGLang runtime — the KV cache
pool, SSD streaming, positional recovery, and sparse reconstruction attention —
and changes **only how the recompute token set is chosen**. The runtime delta is
8 files, reproduced in [`patches/speccache_runtime.diff`](patches/speccache_runtime.diff).

| | Selection signal | Where it is computed |
|---|---|---|
| Full reuse | nothing (query only) | — |
| EPIC | first *N* tokens of each chunk | client |
| CacheBlend | layer-1 KV deviation | runtime |
| QCFuse | query-aware attention over critical layers | runtime |
| **SpecCache** | **deep-layer hidden-state norms of a speculative model** | **client** |

## Repository layout

```text
SpecCache/
├── speccache/                      # evaluation runner (mirrors QCFuse/blend)
│   ├── sglang_speccache_ssd.py     # main runner: QCFuse-compatible CLI + result line
│   ├── spec_selector.py            # ★ the paper: Eq. (1)-(6), scoring + span completion
│   ├── token_align.py              # ★ the paper: Eq. (7), cross-tokenizer alignment
│   ├── baselines.py                # EPIC / full-reuse index policies
│   ├── speccache_common.py         # engine base, prompt assembly, TTFT
│   ├── speccache_config.py         # hyper-parameters
│   └── utils.py                    # datasets + metrics (byte-identical to QCFuse)
├── srt_overlay/                    # the 8 runtime files this project modifies
├── patches/speccache_runtime.diff  # the same delta as a patch, for review
├── tests/                          # 138 CPU tests, no GPU or model weights needed
└── data/eval_data.zip              # LongBench + RULER splits (unzip before running)
```

The full SGLang/QCFuse runtime is **not** redistributed here — see
[NOTICE.md](NOTICE.md). Only the eight files this project changes ship, in
`srt_overlay/`.

## The method

### Sec. 2.2 — Importance score estimation

For a speculative model with `S` layers, the deep layers are the last third,
`D = S - ceil(S/3) + 1`. Each token's score is the mean L2 norm of its hidden
state across those layers:

```
I_i = 1/(S-D+1) · Σ_{l=D}^{S} ‖h_i^(l)‖₂          (Eq. 1)
T_init = TopK(I, K),  K = ⌈ρN⌉                     (Eq. 2)
```

Hidden states are captured with **forward hooks on the decoder layers**, not via
`output_hidden_states=True`. HuggingFace applies the model's final RMSNorm to
the last entry of `hidden_states`, which rescales every token to a near-constant
norm and would destroy exactly the magnitude signal Eq. (1) depends on. This is
verified by a test (`test_hidden_state_scorer_avoids_final_norm_flattening`).

### Sec. 2.3 — Semantic span completion

```
Ĩ_i = (I_i - min I) / (max I - min I)              (Eq. 3)
δ_i = |Ĩ_{i+1} - Ĩ_i| / Ĩ_i                        (Eq. 4)   merge while δ_i < τ_smooth
r_j = |T_init ∩ [u_j,v_j]| / (v_j-u_j+1)           (Eq. 5)
T^s = T_init ∪ ⋃_{r_j ≥ τ_cover} p_j               (Eq. 6)
```

with `τ_smooth = 0.4`, `τ_cover = 0.7`, max span 16 tokens. This stops a TopK
policy from selecting "New" and "City" but missing "York".

### Sec. 2.4 — Cross-tokenizer alignment

Both models tokenize the *same assembled text*, so every token carries a
character span and a selected speculative token expands to **all** overlapping
target tokens (Eq. 7) — no partial entity updates.

## One ambiguity in the paper, made explicit

Sec. 2.3 says the expanded set is capped at "a maximum size" but never gives it.
Taken literally (cap = `K`), span completion would be a no-op: the filled-in
tokens rank below the TopK ones by construction, so pruning back to `K` would
remove exactly what was added — yet Table 1 reports it changing scores at a
fixed ratio. Both readings are therefore implemented and selectable:

- `--budget_mode expand` (default): `T_init` keeps the full budget `K` and
  completion may grow the set to `⌈scale·K⌉`. Paper-literal; the realized ratio
  is ≥ ρ.
- `--budget_mode fixed`: `T_init` is shrunk to `⌈K/scale⌉` so the post-completion
  set lands back on ρ. Use this for a strictly iso-budget comparison.

`--span_budget_scale` (default 1.2) is that cap. **The realized recompute ratio
is always reported on stderr**, so the true budget is never in doubt.

### A second, measured gap: where the budget is enforced

Eq. (2) sizes the budget in the *speculative* model's token space, but Eq. (7)
expands each pick to every overlapping *target* sub-token. When the two
tokenizers differ in granularity, the ratio you ask for is not the ratio you
get. Measured on a real hotpotqa prompt at ρ=0.15:

| speculative vs target tokenizer | realized ratio |
|---|---|
| same granularity | 0.152 (1.0×) |
| speculative coarser (4×) | 0.152 (1.0×) |
| word-level vs sub-word | 0.209 (1.4×) |
| speculative finer (4×) | 0.481 (3.2×) |

This does not affect the paper's headline setting — LLaMA3-1B → LLaMA3-8B share
a tokenizer, so there is no drift — but it does affect cross-family pairs, and
it would silently invalidate an iso-budget comparison against CacheBlend(15%).
`--align_budget target` keeps the highest-importance selections whose combined
target image fits `⌈ρ·N_target⌉`, holding the realized ratio at 0.150 in all
four rows above. Images are kept or dropped whole, so Eq. (7)'s
no-partial-update guarantee still holds. The default stays `spec`
(paper-literal).

## Architecture: two models, one process

QCFuse needs **one** model: its selection signal comes from the target model's
own attention, collected in an extra `QCOMPUTE` pass on the same engine.
SpecCache's signal has to come from a *separate* small model, so two models are
unavoidable — that is the method, not an implementation choice.

Two models does not mean two services. The runner is a single process:

```
python speccache/sglang_speccache_ssd.py     <- one process, one command
├── sgl.Engine(target)      cuda:0           <- SGLang, spawns its own subprocesses
└── HF AutoModelForCausalLM cuda:1           <- speculative model, --spec_device
```

Put them on separate GPUs to remove all memory and SM contention:

```bash
python speccache/sglang_speccache_ssd.py ... --spec_device cuda:1
```

The SGLang engine always takes `cuda:0`. Loading order is safe: SGLang starts
its subprocesses with `spawn`, so they do not inherit the main process's CUDA
context. On a *shared* GPU nothing breaks either — SGLang sizes its KV pool as
`available - total*(1-mem_fraction_static)`, so the speculative model only
shrinks the pool (Qwen3-8B needs ~2.4 GB for 16384 tokens of KV, well within a
40 GB card's headroom). `--mem_fraction_static` is the knob if it gets tight.

**Why the speculative model is not an SGLang engine.** SpecCache needs the
hidden states of the last third of the *layers*; SGLang's `CaptureHiddenMode`
(`NULL`/`LAST`/`FULL`) varies the *token* range and only ever returns the final
layer. SGLang does have per-layer capture via `set_eagle3_layers_to_capture`,
but it concatenates the captured layers and ships them to the client — roughly
450 MB for a 10K-token prompt over ZMQ, far more than the scoring costs. Using
it properly would mean adding a runtime parameter that reduces to per-token
norms inside the engine (~40 KB) before returning. That is a worthwhile change
if the HF scorer turns out to be a large slice of TTFT, but it is not needed to
get results, so it is deliberately not done yet.

**What this costs.** The speculative forward runs through HuggingFace rather
than an optimized serving stack, and that time is charged to TTFT. It therefore
*over*-states SpecCache's TTFT relative to the paper, which reports Score at
~3%. The stderr breakdown prints the tokenize/score/align split every run, so
the size of this effect is measurable on your hardware rather than assumed — I
have no GPU here and have not quantified it.

## Install

**Prerequisite: a working QCFuse install.** SpecCache builds on QCFuse's blend
runtime, and you need QCFuse anyway to run the comparison. So set QCFuse up
first (SGLang 0.5.4 with QCFuse's package files copied over it), then:

```bash
git clone https://github.com/<you>/SpecCache.git
cd SpecCache
./scripts/install.sh              # auto-detects the installed sglang
unzip -o data/eval_data.zip -d data
```

The script backs up the eight originals, overlays SpecCache's versions, and
verifies the result. It is additive and idempotent: QCFuse's blend paths stay
intact, so one install runs **both** runners against the same engine — which is
what makes the TTFT numbers comparable.

If your QCFuse differs from the version this was built against, the script says
so instead of clobbering it (checksums are in `srt_overlay/BASE_VERSIONS.json`);
apply `patches/speccache_runtime.diff` by hand in that case.

Verify it landed:

```bash
python -c "from sglang.srt.utils.cache_blender_info import SelectMode; print(list(SelectMode))"
# must include SelectMode.EXTERNAL and SelectMode.DEVIATION
```

## Run

Identical CLI shape to QCFuse, plus SpecCache's own knobs:

```bash
python speccache/sglang_speccache_ssd.py \
  --model qwen3-8b --model_dir models \
  --spec_model Llama-3.2-1B-Instruct \
  --data_dir data --dataset hotpotqa \
  --baseline speccache --ratio 0.15 \
  --spec_device cuda:1 \
  --size 200 --cache_dir cache/speccache
```

Baselines: `fullcomp`, `fullreuse`, `cacheblend`, `epic`, `speccache`.
`./scripts/run_all.sh` sweeps all of them across all six datasets.

Every run prints exactly one line to **stdout**, in QCFuse's format:

```
Qwen3-8B	hotpotqa	speccache	F1=0.3812	avg_ttft=0.2913s
```

Diagnostics (selection overhead broken into Score/Align as in the paper's
Fig. 6, plus tokenization, and the realized recompute ratio) go to **stderr**.

### Two phases

1. **Offline** — each sample's chunks are prefilled independently (`KVCOMPUTE`,
   positions restarting at 0 per chunk) and their raw pre-RoPE K/V is packed to
   `--cache_dir`. This is the paper's KV Cache Pool. Shared by every reuse
   baseline; built once, then skipped.
2. **Online** — the speculative model scores the assembled prompt, the selected
   target indices are passed to `DO_BLEND_FINISH`, and the runtime recomputes
   those tokens, re-RoPEs the reused KV to its true absolute positions, and
   fuses.

## Notes on fidelity

Things worth knowing before you read the numbers:

- **Selection time is charged to TTFT.** The paper hides Score/Align behind KV
  streaming (Fig. 6) and reports ~5% overhead. Here selection runs before the
  prefill request is issued, so it is on the critical path and added to TTFT —
  the same accounting QCFuse applies to its QCOMPUTE pass. This is conservative
  for SpecCache; the stderr breakdown shows how much would be recoverable.
- **The selection layer recomputes K/V for all tokens.** In this runtime, layer
  `start` computes full K/V and attends with only the selected queries; layers
  after it process the selected tokens alone. Every method here pays it equally
  (CacheBlend needs it for its deviation signal), so comparisons stay controlled.
- **Batch size 1.** The runner issues one request per generate call, which is
  required: the blend attention kernel's position mask compares absolute query
  positions against request-relative key positions, and `_compute_request_boundaries`
  in `indice_select.py` applies a second `cumsum` to an already-cumulative
  `req_len_list`. Both are correct only for a single request, and both are
  inherited from QCFuse rather than introduced here. `_compute_external` raises
  instead of guessing if a flat index list is handed to a multi-request batch.
- **The paper used vLLM 0.4.1.** This is SGLang 0.5.4, chosen for comparability
  with QCFuse. Absolute TTFT will differ from the paper; relative ordering is
  the point.
- **Backbone.** The paper evaluates Mistral-7B / LLaMA3-8B / Yi-Coder-9B; the
  QCFuse harness is set up for Qwen3-8B/14B/32B, LLaMA and Mistral. Chat
  templates for all three families are included.

## Tests

```bash
python -m pytest tests/
# 138 passed
```

No GPU and no model weights required:

- `test_spec_selector.py` — Eq. (1)–(6) directly, plus the forward-hook scorer
  against a real (randomly initialised, tiny) `LlamaForCausalLM`, including a
  test that the LM head never runs.
- `test_token_align.py` — Eq. (7), across coarser/finer/identical tokenizers.
- `test_runtime_selectors.py` — loads the **real** `srt/utils/indice_select.py`
  and drives `SelectMode.EXTERNAL` and `SelectMode.DEVIATION` with CPU tensors,
  so the client↔runtime index contract is verified rather than assumed.
- `test_runner_contract.py` — baselines, blend arguments, the stdout format,
  and the two cache-identity guards described below.
- `test_real_data.py` — an integration pass over the real LongBench/RULER files.

Two assumptions tests cannot settle here are checked at runtime instead, because
both fail *silently* rather than loudly:

- **Runner tokenizer == engine tokenizer.** The first blended sample compares
  the runner's token count against the `prompt_tokens` the engine reports, and
  aborts on a mismatch rather than recomputing the wrong tokens.
- **Cache matches the prompt.** The KV cache is keyed only by (model, dataset,
  sample index), so a cache built from a different tokenizer, template or
  dataset would be reused. A cache *shorter* than the prompt raises deep in the
  blend path; a cache *longer* than it produces plausible but wrong answers.
  The packed metadata's token count is checked before warmup touches the blend
  path.

## License

MIT — see [LICENSE](LICENSE). Third-party attribution in [NOTICE.md](NOTICE.md).

## Citation

```bibtex
@inproceedings{wen2026speccache,
  title     = {SpecCache: Speculative KV Cache Reuse for Efficient RAG Serving},
  author    = {Wen, Zijian and Zhang, Tao and Chen, Shuangwu and Ye, Shenghao and
               Guo, Yu and Chen, Qirui and Shuai, Jingxian and Hou, Yunpeng and
               He, Huasen and Yang, Jian},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for
               Computational Linguistics (Volume 1: Long Papers)},
  pages     = {18861--18871},
  year      = {2026},
  url       = {https://aclanthology.org/2026.acl-long.859/}
}
```
