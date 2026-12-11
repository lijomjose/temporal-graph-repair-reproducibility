"""Download the upstream files used by the blind test and check their SHA-256 against
blind_input_manifest.json. Added after the blind test (11 December 2026) to make the replay
self-contained; it is not one of the frozen files listed in FREEZE.txt.

Usage: python fetch_blind_inputs.py --raw DIR
Layout written under DIR (as blind_inputs.py expects):
  ning/output/proposed_elmo_lr0.001_seed102.matres.output, ning/data/testset-temprel.xml
  omni/test/{1..10}_final.json, omni/train/{11..30}_final.json
"""
import argparse, hashlib, json, sys, urllib.request
from pathlib import Path

NING = ('qiangning/NeuralTemporalRelation-EMNLP19', 'f3015d5588b74341d98668d5a04897bea467c2ea')
OMNI = ('AlonEirew/event-relation-resources', 'e4ea4055fbfeae79ac570252a18f198acaf2da5a')


def upstream(local):
    if local.startswith('ning/'):
        return NING, local[len('ning/'):]
    split, name = local.split('/')[1:]
    return OMNI, f'tre_datasets/OmniTemp/{split}/{name}'


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--raw', type=Path, required=True); a = ap.parse_args()
    expected = json.loads((Path(__file__).resolve().parent / 'blind_input_manifest.json').read_text())['sources']
    bad = 0
    for local, digest in sorted(expected.items()):
        (repo, rev), src = upstream(local)
        p = a.raw / local
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(urllib.request.urlopen(f'https://raw.githubusercontent.com/{repo}/{rev}/{src}', timeout=60).read())
        ok = hashlib.sha256(p.read_bytes()).hexdigest() == digest
        bad += not ok
        print(('OK      ' if ok else 'MISMATCH'), local)
    sys.exit(f'{bad} file(s) do not match blind_input_manifest.json' if bad else 0)
