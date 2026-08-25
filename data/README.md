# Evaluation data

`eval_data.zip` holds the six ready-to-run JSONL splits, 200 samples each:

- LongBench (MIT): `musique.jsonl`, `2wikimqa.jsonl`, `hotpotqa.jsonl`
- RULER (Apache-2.0): `ruler_mv.jsonl`, `ruler_mq.jsonl`, `ruler_vt.jsonl`

RULER samples are split into 20 chunks; LongBench samples are capped at 20 and
may contain fewer. Average context is roughly 10K tokens.

Extract before running:

```bash
unzip data/eval_data.zip -d data
```

Then pass `--data_dir data`. The archive is byte-identical to QCFuse's
`data/qcfuse_data.zip`, so both systems evaluate on exactly the same inputs.
