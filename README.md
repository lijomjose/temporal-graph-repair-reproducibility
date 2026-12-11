# Weighted Temporal-Event Graph Repair — Public Reproduction Package

[Public source repository](https://github.com/lijomjose/temporal-graph-repair-reproducibility).

Original Python source is licensed under [Apache 2.0](LICENSE), and original derived results, the figure, and documentation under [CC BY 4.0](DATA_LICENSE.md). See [citation information](CITATION.cff) and [attribution notice](NOTICE). Upstream datasets retain their own terms.

Public reproduction companion to **How much can consistency repair improve temporal relation extraction? A bound from predictions alone**, by Lijo M Jose, Nikhila KN and Deepu Benson. This archive contains the authors' analysis software, aggregate and document-level results, input checksums, and the table reference and figure source. No corpus text, event-pair predictions, reference labels or individual edit lists are redistributed. All paths below are relative to the extracted folder.

## Check the paper without downloading a corpus

Python 3.12 is sufficient for the first command. It recalculates every data row of the three printed tables from the document-level and oracle records; it also checks the attained score extrema used in Fig. 1 and the four exact solvers' certificates of optimal cost.

```bash
python manuscript/lre/audit_tables.py
```

Expected: 20 data rows, four exact methods agree on 45 documents; TCR has 12,757,500 repairs and a maximum of 30 edits; the best OmniTemp score is in [56.7681%, 59.1075%]. To draw the figure (PNG and PDF), install matplotlib and run `python manuscript/lre/figure.py`. The figure displays attained endpoints for each edit count; intermediate scores are not implied.

## Reconstruct the inputs and replay the analysis

Source versions and SHA-256 hashes of every input are pinned in `experiments/2026-12-support/results/input_manifest.json`. Install `requirements.txt` in a clean Python 3.12 environment. Check the upstream terms before running: [OmniTemp release](https://github.com/AlonEirew/event-relation-resources/tree/e4ea4055fbfeae79ac570252a18f198acaf2da5a/tre_datasets/OmniTemp) and [released TCR scores](https://github.com/qiangning/NeuralTemporalRelation-EMNLP19/tree/f3015d5588b74341d98668d5a04897bea467c2ea). The acquisition script reads the 20 OmniTemp **training** documents only, plus the published TCR split and supporting metadata. The TCR release is an external diagnostic, not a prospective replication. The two generated files separate predictions from evaluation labels. The adapter always verifies the upstream hashes, reference hash, candidate keys and winning labels. It fails on any probability/weight hash mismatch by default; see [floating-point reproducibility](CODE_AVAILABILITY.md) for the separately audited `--allow-score-drift` mode.

```bash
set -e
run=experiments/2026-12-support
work=$(mktemp -d)
mkdir -p "$work/results"
export OPENBLAS_CORETYPE=SkylakeX OPENBLAS_NUM_THREADS=1
python "$run/inputs.py" --fetch --raw "$work/raw" --scratch "$work/cache" --expected "$run/results/input_manifest.json" --manifest "$work/input_manifest.json"
python "$run/unlabelled_ceiling.py" --predictions "$work/cache/predictions.json" --out "$work/results/unlabelled_ceiling.json"
python "$run/pilot.py" --scratch "$work/cache" --out "$work/results" --seconds 3
python "$run/headroom.py" --scratch "$work/cache" --out "$work/results/headroom.json"
python "$run/mixed_oracle.py" --scratch "$work/cache" --out "$work/results/mixed_oracle.json"
python "$run/sensitivity.py" --scratch "$work/cache" --results "$work/results"
python "$run/equality_ablation.py" --scratch "$work/cache" --results "$work/results"
python "$run/check_support.py" --output "$work/results/exhaustive.json"
python "$run/check_dp.py" --output "$work/results/dp_validation.json"
python manuscript/lre/audit_tables.py --results "$work/results"
```

If the upstream files are already present, use the local aliases in the manifest, point `--raw` at their root and omit `--fetch`. If an otherwise verified kernel produces changed probabilities, rerun with `--allow-score-drift`; never suppress a changed candidate label or source hash. The structural truth tables need no corpus. Solver time limits are per document and wall times depend on the machine: report a nonzero gap as such, or rerun with a larger time limit. Timing fields need not reproduce byte for byte. The two corpora are scored separately over their annotated pairs. The date of the retrospective protocol and the scope of uncertainty estimates are documented in the manuscript and design record.

## File guide

- `priority_one/`: feasibility, conflict support, chain profiles, weighted baselines and exact solvers.
- `experiments/2026-12-support/`: adapters, prediction-only calculation, benchmark and structural checks; `design.md` records the design of the earlier paired solver comparison.
- `results/documents.json` and `summary.json` under that directory: counts, coverage and optimization results. `unlabelled_ceiling.json`: prediction-only caps. `headroom.json`: sharp TCR score envelope. `mixed_oracle.json`: bounded OmniTemp optimum. `equality_ablation.json` and `sensitivity.json`: supplementary comparisons.
- `manuscript/lre/`: table checker, expected result rows, and figure source. The manuscript is maintained outside this public repository.
- `CODE_AVAILABILITY.md`: hardware, kernel and hash scope; licence and archive status.
- `SHA256SUMS.txt`: digests of the other public release members. On systems with sha256sum, run `sha256sum -c SHA256SUMS.txt` from the extracted folder.
