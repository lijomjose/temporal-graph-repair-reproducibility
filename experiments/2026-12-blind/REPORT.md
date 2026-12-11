# Blind test of the prediction-only bound: report

The protocol (PROTOCOL.md) and code were frozen at local commit 282a9f5 (2026-12-04 01:59 UTC), before any test file was downloaded. The prediction-only decisions were sealed at commit c5246b0 (01:59:55 UTC), before any reference label was read. After unsealing, all 14 file hashes listed in FREEZE.txt still match. There were no deviations from the protocol. The freeze is self-attested (local git commits and SHA-256 values) and has not been externally registered.

## Inputs

- All 12 test files match the upstream git blobs at the pinned commits.
- MATRES test: 20 documents, 837 pairs. A label-blind parse confirmed that the pair keys and their orientation match the reference, and that all 384 event IDs are consistent within each document.
- OmniTemp test: 10 documents, 1,082 pairs. The reference pairs equal the candidate set (no deviation).
- Prediction file SHA-256: 75fe11cd0318ee8f0157124002575e0d35ab75229c5e2f0f56847153266cf8a0 (OPENBLAS_CORETYPE=SkylakeX).

## Results

| Test set | Decisive predictions | Refined cap (points), sealed | Decision, sealed | Raw micro-F1 | Best gain with references | Exact min-cost repair ΔF1 | Insertion ΔF1 |
|---|---:|---:|---|---:|---:|---:|---:|
| MATRES (Ning et al. seed 102) | 825 | 0.4260 | ruled out | 74.823 | 0.2417 (exact; 180 repairs; 5 edits, 0 correct lost) | −0.065 | −0.065 |
| OmniTemp (lexical, fitted on 20 training docs) | 1,064 | 20.9091 | not ruled out | 41.236 | 2.7164 to 6.1446 (122 wrong withdrawn; 256 wrong in support) | −0.905 | −1.509 |

- **Import check.** MATRES accuracy 0.6989, precision 0.7042, recall 0.7981 and F1 0.7482, identical to Ning et al.'s README.
- **Consistency check.** The best attainable gain stays at or below the sealed cap on both test sets. The mixed-oracle fallback was not needed.
- **Other prediction-only caps (sealed).**
  - MATRES: whole-graph 41.3882, support 1.0410, linear 0.4260. Support alone would not have decided the case; the cycle-rank cap did.
  - OmniTemp: whole-graph 76.5975, support 26.8933, linear 21.3227. 5 of 9 blocks kept the conservative cap.

## Interpretation

The paper's asymmetric finding held on held-out test data whose references were opened only after the decision was recorded. For the same neural model on its in-domain test set, the cheap screen ruled out a one-point gain; with the references, the best repair gained 0.24 points. For the lexical classifier, the screen was inconclusive, a 2.7-point gain was attainable, and confidence-based repairs lowered F1, as in the development data.

## Limits

- Both test sets are small (20 and 10 documents).
- The MATRES predictions come from the same released model and seed as the TCR study. The OmniTemp predictor is weak (F1 41).
- No contemporary encoder or language model was tested.
- The freeze is documented only by local commits and hashes.
