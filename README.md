# Weighted Temporal-Event Graph Repair — Public Reproduction Package

[Public source repository](https://github.com/lijomjose/temporal-graph-repair-reproducibility).

Original software (Python, C and shell) is licensed under [Apache 2.0](LICENSE), and original derived results, the figures, and documentation under [CC BY 4.0](DATA_LICENSE.md). See [citation information](CITATION.cff) and [attribution notice](NOTICE). Upstream datasets retain their own terms.

Public reproduction companion to **How much can consistency repair improve temporal relation extraction? A bound from predictions alone**, by Lijo M Jose, Nikhila KN and Deepu Benson. This archive contains the authors' analysis software, aggregate and document-level results, input checksums, the table reference, figure sources, and the records of the additional experiments (blind test, calibration, machine-checked Theorem 1, exhaustive graph checks through five events). No corpus text, event-pair predictions, reference labels or individual edit lists are redistributed. All paths below are relative to the extracted folder.

Verify `sha256sum -c SHA256SUMS.txt` before regenerating figures; renderers and timestamps can change output bytes. For the blind replay use a Git clone at the cited revision.

## Check the paper without downloading a corpus

Python 3.12 is sufficient for the first command. It recalculates every data row of the four printed tables from the document-level, oracle and blind-test records; it also checks the attained score extrema used in Fig. 2 and the four exact solvers' certificates of optimal cost.

```bash
python manuscript/lre/audit_tables.py
```

Expected: 22 data rows across Tables 1–4, four exact methods agree on 45 documents; TCR has 12,757,500 repairs and a maximum of 30 edits; the best OmniTemp score is in [56.7681%, 59.1075%]. To draw the figures (PNG and PDF), install matplotlib (`requirements-optional.txt`) and run `python manuscript/lre/figure2.py` (Fig. 1, the six-event support example; it also asserts the example's properties with the paper's code) and `python manuscript/lre/figure.py` (Fig. 2, the TCR score envelope). Fig. 2 displays attained endpoints for each edit count; intermediate scores are not implied. Both scripts accept `--submission DIR` to write journal figure files (EPS and 1200-dpi TIFF).

## Reconstruct the inputs and replay the analysis

Source versions and SHA-256 hashes of every input are pinned in `experiments/2026-12-support/results/input_manifest.json`. Install `requirements.txt` in a clean Python 3.12 environment. Check the upstream terms before running: [OmniTemp release](https://github.com/AlonEirew/event-relation-resources/tree/e4ea4055fbfeae79ac570252a18f198acaf2da5a/tre_datasets/OmniTemp) and [released TCR scores](https://github.com/qiangning/NeuralTemporalRelation-EMNLP19/tree/f3015d5588b74341d98668d5a04897bea467c2ea). The acquisition script reads the 20 OmniTemp **training** documents only, plus the published TCR split and supporting metadata. The TCR release is an external diagnostic, not a prospective replication. The two generated files separate predictions from evaluation labels. The adapter always verifies the upstream hashes, reference hash, candidate keys and winning labels. It fails on any probability/weight hash mismatch by default; see [floating-point reproducibility](CODE_AVAILABILITY.md) for the `--allow-score-drift` option.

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

## Additional experiments

These folders hold the experiments added during the pre-submission audit (manuscript §5 Computational checks, §6.2 calibration, §6.3 blind test, §7 Limitations). Each has its own README or report.

| Folder or file | Manuscript | Run |
|---|---|---|
| `experiments/2026-12-blind/` | §6.3, Table 4: blind test on the official MATRES and OmniTemp test sets | `bash experiments/2026-12-blind/replay_blind.sh` (internet; see its README for what a replay can and cannot establish) |
| `experiments/2026-12-support/calibration.py`, `results/calibration.json` | §6.2: nested-cross-validated temperature scaling of the OmniTemp scores | `python experiments/2026-12-support/calibration.py --raw "$work/raw" --scratch "$work/cache" --out "$work/results/calibration.json"` after the input step above |
| `experiments/2026-12-support/check_theorem1_z3.py`, `results/theorem1_z3.json` | §5: Theorem 1, its boundary case, monotonicity, tightness and decision rule proved with Z3 | `pip install z3-solver==5.4.2.0`, then `python experiments/2026-12-support/check_theorem1_z3.py --output "$work/theorem1_z3.json"` |
| `experiments/2026-12-theory/` | §5: exhaustive three- to five-event checks and three- to four-event production comparisons | `bash experiments/2026-12-theory/run_checks.sh` (GCC) |
| `requirements-optional.txt` | Figures and Z3 | not needed for the main analysis |

## File guide

- `priority_one/`: feasibility, conflict support, chain profiles, weighted baselines and exact solvers.
- `experiments/2026-12-support/`: adapters, prediction-only calculation, benchmark and structural checks; `design.md` records the design of the earlier paired solver comparison.
- `results/documents.json` and `summary.json` under that directory: counts, coverage and optimization results. `unlabelled_ceiling.json`: prediction-only caps. `headroom.json`: sharp TCR score envelope. `mixed_oracle.json`: bounded OmniTemp optimum. `equality_ablation.json` and `sensitivity.json`: supplementary comparisons.
- `manuscript/lre/`: table checker, expected result rows (Tables 1–4) and figure sources (`figure2.py` for Fig. 1, `figure.py` for Fig. 2). The manuscript is maintained outside this public repository.
- `CODE_AVAILABILITY.md`: hardware, kernel and hash scope; licence and archive status.
- `SHA256SUMS.txt`: digests of the other public release members. On systems with sha256sum, run `sha256sum -c SHA256SUMS.txt` from the extracted folder.
