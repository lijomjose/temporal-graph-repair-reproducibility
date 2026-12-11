# Code and result availability

This repository is the reviewable source for Online Resource 1 accompanying the manuscript *How much can consistency repair improve temporal relation extraction? A bound from predictions alone*. It contains original source, input hashes, derived aggregate/document-level result tables, a table audit and figure source. It contains **no upstream text, event-pair prediction vectors, reference annotations, or individual edit logs**. Fetch upstream data only under the original distributor's terms; source links and exact revisions are in README.md and the input manifest.

Public source repository: https://github.com/lijomjose/temporal-graph-repair-reproducibility. The final manuscript should cite a version-specific commit or release once the upload is verified. A GitHub repository URL is not a persistent archive DOI. Original Python code is licensed under Apache 2.0; original derived numerical results, figures and documentation are under CC BY 4.0. See LICENSE, DATA_LICENSE.md, NOTICE and CITATION.cff. Neither licence covers upstream datasets. A permanent archive DOI has not been deposited.

## Floating-point reproducibility

The frozen inputs used Python 3.12, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 and threadpoolctl 3.6.0. NumPy and SciPy linked OpenBLAS 0.3.30, with `OPENBLAS_CORETYPE=SkylakeX` and `OPENBLAS_NUM_THREADS=1` on the x86-64 environment. In the tested runtime this setting reproduced the complete prediction manifest hash `513b1d2a024a1bc3aac72d66e7e2fcaaca2fda6f48497cf57bbb420b9cfd773e`. We also reran the same code on Haswell and Nehalem OpenBLAS kernels. Compared with the frozen SkylakeX output, 46 and 34 individual integer weights changed by one unit respectively; no winner label, deleted assertion count or score changed. The exact minimum deletion cost increased by one in OmniTemp document 16 (Haswell) and documents 16 and 18 (Nehalem). These are three tested kernels, not an assurance about all architectures.

The input adapter requires exact upstream source hashes, reference-label hash, candidate keys and winning-label fingerprint `c46949e6f43453ee62f0c8f4033ac59ab8d8dfefd3d4559dc49f4a409b6adc0e`. By default, it *also* requires the entire prediction file hash to agree. Pass `--allow-score-drift` only to permit score/weight differences **after** the key/label and reference checks pass. The command prints a warning and the resulting weighted costs should be compared with the supplied derived tables, rather than asserted byte-identical. The prediction-only certificate depends on labels and graph structure, not probabilities.

For exact reconstruction in the tested environment:

```bash
export OPENBLAS_CORETYPE=SkylakeX OPENBLAS_NUM_THREADS=1
python experiments/2026-12-support/inputs.py --fetch --raw "$work/raw" --scratch "$work/cache" --expected experiments/2026-12-support/results/input_manifest.json --manifest "$work/input_manifest.json"
```

Use a clean `work` directory outside this repository. See README.md for the remaining analysis commands. The manuscript is maintained separately. The result rows can be verified against `manuscript/lre/expected_tables.txt` with `python manuscript/lre/audit_tables.py`.
