# Blind test on the official MATRES and OmniTemp test sets (manuscript §6.3, Table 4)

The protocol was frozen before the test files were downloaded, and the prediction-only decisions
were sealed before any test reference label was read. The steps were run on 4 December 2026 by
Claude (Anthropic), at the authors' request, in the authors' private working repository.

| File | Role | Committed at (private repository) |
|---|---|---|
| `PROTOCOL.md` | Question, data, predictors, candidate sets, decision rule, secondary analyses | 282a9f5, freeze |
| `FREEZE.txt` | SHA-256 of the 13 frozen files | 282a9f5, freeze |
| `blind_inputs.py`, `blind_unseal.py` | Prediction-only input builder; unsealing and analysis | 282a9f5, freeze |
| `blind_input_manifest.json` | Source hashes, prediction hash, label-blind MATRES check | c5246b0, seal |
| `unlabelled_ceiling_blind.json` | Prediction-only caps per document and corpus | c5246b0, seal |
| `SEALED_DECISIONS.json` | Refined caps and the one-point decisions | c5246b0, seal |
| `results/blind_results.json`, `REPORT.md` | Unsealed results | 3898cd5, unseal |
| `FREEZE_RECORD.txt` | Hashes and commit times, for an external timestamp | added later |
| `frozen/` | Byte-identical copies of the two frozen files that differ from this repository's current versions | added later |
| `fetch_blind_inputs.py`, `replay_blind.sh` | Download and full replay with comparison | added 11 Dec 2026 |

## Replay

```bash
bash experiments/2026-12-blind/replay_blind.sh            # from the repository root, in a git clone
```

The script does the following:
1. Clones the repository.
2. Restores the two frozen files in `frozen/`, then checks all 13 hashes in `FREEZE.txt`.
3. Downloads the pinned upstream files and checks them against `blind_input_manifest.json`.
4. Rebuilds the predictions and the prediction-only caps.
5. Checks the prediction hash and independently recomputes the sealed decisions before unsealing.
6. Compares every output with the committed records, ignoring timing fields.

Byte-identical OmniTemp predictions need `OPENBLAS_CORETYPE=SkylakeX` (x86-64 with AVX-512); the script sets it, overriding any value in the shell. Other kernels may change integer weights. A hash mismatch stops the replay before evaluation. The optional argument is an existing parent directory for a new temporary workspace.

**Why `frozen/` exists.** This repository's `experiments/2026-12-support/inputs.py` was later
revised: it gained a label fingerprint and `--allow-score-drift`. Also, `priority_one/validate.py`
is not part of the public release. Both appear in `FREEZE.txt`. The replay therefore runs with
the frozen copies, so the hash check covers exactly the code that produced the sealed decisions.

## What the replay can and cannot establish

- **It can establish** that the committed code and the pinned public inputs reproduce the
  committed decisions and results.
- **It cannot establish** that the decisions were sealed before the references were read in the
  original run. That order rests on the commit sequence freeze (282a9f5) → seal (c5246b0) →
  unseal (3898cd5) in the authors' private repository. Its local timestamps and file times are
  self-attested and have not been externally registered.
- **What would help:** publishing `FREEZE_RECORD.txt`, or that history, timestamps the files
  before submission. It does not prove the order.

## Correction

`REPORT.md` says that "all 14 file hashes listed in FREEZE.txt still match". `FREEZE.txt` lists
**13** files. The count was misstated when the report was written; all 13 hashes match.
`REPORT.md` is left unchanged because it is part of the unseal record.
