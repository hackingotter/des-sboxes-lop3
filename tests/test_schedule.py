# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

import json
import random
from pathlib import Path

from desboxes.circuit import NUM_INPUTS, Circuit
from desboxes.schedule import min_peak_order

ROOT = Path(__file__).parent.parent


def _random_circuit(rng, n):
    c = Circuit()
    for _ in range(n):
        refs = rng.sample(range(c.size), 3)
        c.add(*refs, rng.randrange(1, 255))
    tail = list(range(NUM_INPUTS + n // 2, c.size))
    c.outputs = [rng.choice(tail) for _ in range(4)]
    return c.compacted()


def _all_topo_orders(c):
    n = len(c.nodes)
    preds = [
        {r - NUM_INPUTS for r in (nd.a, nd.b, nd.c) if r >= NUM_INPUTS} for nd in c.nodes
    ]

    def rec(done, order):
        if len(order) == n:
            yield list(order)
            return
        for i in range(n):
            if i not in done and preds[i] <= done:
                done.add(i)
                order.append(i)
                yield from rec(done, order)
                order.pop()
                done.discard(i)

    yield from rec(set(), [])


def test_min_peak_matches_brute_force():
    rng = random.Random(5)
    for _ in range(60):
        c = _random_circuit(rng, rng.randint(3, 8))
        for fuse in (False, True):
            brute = min(
                c.peak_live(order=[NUM_INPUTS + i for i in o], fuse=fuse)
                for o in _all_topo_orders(c)
            )
            out, peak, exact = min_peak_order(c, fuse=fuse)
            assert exact and peak == brute
            assert out.peak_live(fuse=fuse) == peak
            assert out.output_tables() == c.output_tables()


def test_eager_accumulation_frees_outputs():
    # Outputs are accumulated as soon as they are defined, so x1..x3 never
    # pile up: peak is 3 inputs + 1 freshly defined output.
    c = Circuit()
    x1 = c.add(0, 1, 1, 0x3C)
    x2 = c.add(0, 2, 2, 0x3C)
    x3 = c.add(1, 2, 2, 0x3C)
    x4 = c.add(0, 1, 2, 0x96)
    c.outputs = [x1, x2, x3, x4]
    assert c.peak_live(fuse=False) == 4
    # x1..x3 are 2-input and otherwise unused, so they fuse into *out_k.
    assert c.fusable_outputs() == [True, True, True, False]
    assert c.peak_live() == 3


def test_scheduling_assembled_circuits_keeps_them_correct():
    asm = json.loads((ROOT / "results/cgp_s5s3/assembled.json").read_text())
    for s, cd in enumerate(asm["circuits"]):
        c = Circuit.from_dict(cd)
        out, peak, exact = min_peak_order(c)
        assert exact and out.verify(s)
        assert peak <= c.peak_live()
        assert out.acc_count() == c.acc_count()
