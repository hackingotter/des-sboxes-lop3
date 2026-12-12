# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

import json
import random
from pathlib import Path

import pytest

from desboxes.circuit import Circuit
from desboxes.keyxor import optimize_key, verify_physical
from desboxes.resynth import synthesize, make_window, normalize

ROOT = Path(__file__).resolve().parent.parent


def _ours(s):
    return Circuit.from_dict(json.loads((ROOT / f"results/sat_baseline/s{s}_acc.json").read_text())["circuit"])


@pytest.mark.parametrize("s", range(1, 9))
def test_baselines_absorb_nothing(s):
    c = _ours(s)
    assert c.absorbed_inputs() == ()
    assert c.key_count() == c.acc_count() + 6
    assert verify_physical(c, s - 1)


def test_absorb_constraint_respected():
    c = normalize(_ours(6))
    tt = c.simulate()
    cons = c.input_consumers(2)
    win = make_window(c, set(cons), tt)
    if win is None:
        pytest.skip("non-convex window")
    j = win.inputs.index(2)
    for r in range(len(win.nodes), len(win.nodes) + 3):
        sol = synthesize(win, r, absorb={j}, conf_budget=200000)
        if sol:
            gates, _ = sol
            m = len(win.inputs)
            for js, imm in gates:
                if j in js:
                    from desboxes.circuit import lop3_support
                    dep = lop3_support(imm)
                    assert sum(dep) <= 2
            return
    pytest.skip("no solution within budget")


def test_optimize_key_short_run_stays_correct():
    c = _ours(4)
    b = optimize_key(c, 3, 5, random.Random(0), log=lambda *_: None)
    assert b.verify(3) and verify_physical(b, 3)
    assert b.key_count() <= c.key_count()
