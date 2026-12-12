# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""Aggregate CGP throughput: proposals per wall-second at a given worker count.

Runs `--workers` independent single-trial processes at once, each running
the incumbent of one box (round-robin over --boxes) for --seconds of
thread-CPU time, mode 1, cap --cap. Prints and appends one JSON line per
(library, workers) to --out. Compare libraries with --lib (repeatable).
"""
import argparse
import concurrent.futures as cf
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]


def trial(lib, box, seed, seconds, cap, base):
    os.environ['DESBOXES_CGP_LIBRARY'] = lib
    for k in ('DESBOXES_CGP_CHECKPOINT', 'DESBOXES_CGP_STRICT_CAP', 'DESBOXES_CGP_REPAIR3',
              'DESBOXES_CGP_ELITE', 'DESBOXES_CGP_DYNCAP'):
        os.environ.pop(k, None)
    from desboxes.circuit import Circuit
    from desboxes.resynth import normalize
    from desboxes.cgp import genotype, run
    c = normalize(Circuit.from_dict(json.loads(Path(base).read_text())['circuits'][box - 1]))
    os.environ['DESBOXES_CGP_SLACK'] = str(cap - c.lut_count())
    t0 = time.time()
    r = run(genotype(c, seed + 100), box - 1, seed + 10000 * (box - 1), seconds, 1)
    return dict(box=box, iterations=r['iterations'], cpu=r['cpu'], wall=time.time() - t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lib', action='append', required=True)
    ap.add_argument('--workers', default='12,16,20,24')
    ap.add_argument('--boxes', default='1,8')
    ap.add_argument('--seconds', type=float, default=120)
    ap.add_argument('--cap', type=int, default=30)
    ap.add_argument('--base', default=str(ROOT / 'results/cgp_s5s3/assembled.json'))
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    boxes = [int(b) for b in a.boxes.split(',')]
    for lib in a.lib:
        for w in map(int, a.workers.split(',')):
            t0 = time.time()
            with cf.ProcessPoolExecutor(w) as pool:
                rs = list(pool.map(trial, [lib] * w, [boxes[i % len(boxes)] for i in range(w)],
                                   range(w), [a.seconds] * w, [a.cap] * w, [a.base] * w))
            wall = max(r['wall'] for r in rs)
            props = sum(r['iterations'] for r in rs)
            rec = dict(lib=Path(lib).name, workers=w, seconds=a.seconds, wall=round(wall, 1),
                       proposals=props, agg_per_wall_s=round(props / wall),
                       per_cpu_s=round(props / sum(r['cpu'] for r in rs)),
                       per_box={b: round(sum(r['iterations'] / r['cpu'] for r in rs if r['box'] == b)
                                         / sum(r['box'] == b for r in rs))
                                for b in boxes if any(r['box'] == b for r in rs)},
                       elapsed=round(time.time() - t0, 1))
            print(json.dumps(rec), flush=True)
            with a.out.open('a') as f:
                f.write(json.dumps(rec) + '\n')


if __name__ == '__main__':
    main()
