# Blind test of the prediction-only bound: frozen protocol

Written 2026-12-04 (UTC 01:57), before any MATRES or OmniTemp test file was downloaded. The analysis scripts named in §6 are committed together with this file. Its hash and commit are recorded in `FREEZE.txt`, and test reference labels are not read until that commit exists.

Who ran it: Claude (AI), at the request of co-author Deepu Benson. The co-authors approved using up both reserved test sets on 4 December 2026. The freeze is self-attested: the timestamp and hash are not externally notarised.

## 1. Question

Before the test references are opened, does the prediction-only bound rule out a gain of one micro-F1 point from nonredundant repair on fresh predictions? Once the references are opened, is the decision consistent with the best gain the references permit?

## 2. Data and predictors (fixed)

**MATRES test.**
- Predictions: `output/proposed_elmo_lr0.001_seed102.matres.output` from qiangning/NeuralTemporalRelation-EMNLP19 at commit f3015d5588b74341d98668d5a04897bea467c2ea. This is the same model, seed and file type as the TCR study.
- References: `data/testset-temprel.xml` at the same commit.
- Winning label: the index stored in the score file, as for TCR.

**OmniTemp test.**
- Documents: `tre_datasets/OmniTemp/test/1_final.json` … `10_final.json` from AlonEirew/event-relation-resources at commit e4ea4055fbfeae79ac570252a18f198acaf2da5a. The `test_orig/` folder is not used.
- Predictor: the paper's lexical logistic classifier (same features, C = 1, L-BFGS, tol 1e-6, max_iter 1000, one thread), fitted once on all 20 training documents (IDs 11–30) and applied to the 10 test documents.
- Numerical environment: `OPENBLAS_CORETYPE=SkylakeX`.
- Tie order: BEFORE, AFTER, EQUAL, VAGUE. Weight: top probability × 1000, rounded half up.

## 3. Candidate sets

- **MATRES:** the pairs in the score file. Before unsealing, a label-blind parse of the reference XML (reading only DOCID, SOURCE, TARGET and token positions; the LABEL attribute is deleted on reading) must show the same pair keys in the same orientation, and event IDs that are consistent document-wide.
- **OmniTemp test:** every unordered pair of the supplied event mentions, oriented by token position, as in the paper. After unsealing, the reference pairs must equal this set. If they do not, this is reported as a deviation and scoring uses the reference pairs.

## 4. Primary endpoint, recorded before unsealing

For each corpus, run `unlabelled_ceiling.py` unchanged on the prediction file. It reports four caps on the gain (whole-graph rank, support size, active-block rank, refined cap). Decision rule, fixed now: a one-point gain is **ruled out** if the refined cap is below 1.00 point, and **not ruled out** otherwise. Both decisions are written to `SEALED_DECISIONS.json` and committed before the references are read.

## 5. Secondary analyses, after unsealing

1. Raw counts (P, G, T) and exact decisive micro-F1 (the paper's metric). For MATRES, an import check against the accuracy reported in Ning's README (0.6989). A mismatch is investigated and reported; it does not alter the sealed decision.
2. The best gold-assisted gain over nonredundant repairs:
   - exact enumeration (the method of headroom.py) when every active block is strict-only with at most 8 events and 18 assertions;
   - otherwise, a bracket: the attained lower bound (the method of mixed_oracle.py: 36 orders per block, seed 20261203, keeping correct and outside-support assertions when they are jointly feasible) and the support upper bound 2T/(P+G−W). Pre-specified fallback: if in some document the correct and outside-support assertions are not jointly feasible, that document starts from the outside-support assertions, inserts its correct supported assertions first (highest weight first), and then applies the same 36 orders to the wrong ones. Use of this fallback is reported per document.
3. Consistency check: the best attainable gain must not exceed the refined cap. A violation would indicate an error and is reported as such.
4. Descriptive: F1 of confidence-ordered insertion and of exact minimum-cost repair (block DP).
5. Every outcome is reported, whether the screen is decisive or not. No threshold, predictor, seed or document set is changed after this point. Any deviation is listed in `REPORT.md`.

## 6. Code (frozen with this file)

- `blind_inputs.py`: builds `predictions.json` without reading reference labels; writes a source manifest.
- `../2026-12-support/unlabelled_ceiling.py`: unchanged.
- `blind_unseal.py`: reads the references only after `SEALED_DECISIONS.json` exists in a committed state; writes `evaluation_only.json` and runs §5.
