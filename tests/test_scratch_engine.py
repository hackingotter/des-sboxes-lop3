# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""Tests for the lop3synth C engine (notes/scratch_synth_plan.md §4 items 1-7)."""
import json
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from desboxes.circuit import Circuit
from desboxes.sboxes import INPUT_VAR_MASKS, target_columns

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="session")
def engine_bin(tmp_path_factory):
    env = os.environ.get("LOP3SYNTH")
    if env:
        return env
    cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if not cc:
        pytest.skip("no C compiler")
    out = tmp_path_factory.mktemp("engine") / "lop3synth"
    srcs = sorted(str(p) for p in (ROOT / "engine").glob("*.c"))
    subprocess.run([cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-o", str(out), *srcs, "-lm"],
                   check=True)
    return str(out)


def hexes(targets):
    return [f"{t:016x}" for t in targets]


def synth(engine_bin, tmp_path, targets, *args, box=0, name="run"):
    out = tmp_path / f"{name}.jsonl"
    cmd = [engine_bin, "synth", "--targets", *hexes(targets), "--box", str(box), "--out", str(out), *map(str, args)]
    subprocess.run(cmd, check=True, timeout=120)
    return [json.loads(line) for line in out.read_text().splitlines()]


def circuits(records):
    return [r for r in records if r["kind"] == "circuit"]


def check_record(r, targets):
    c = Circuit.from_dict(r["circuit"])
    assert c.output_tables() == list(targets)
    assert r["gates"] == c.lut_count() == len(c.nodes)
    assert r["fusable"] == sum(c.fusable_outputs())
    assert r["ctx"] == 2 * r["gates"] - r["fusable"]
    assert r["depth"] == c.depth()
    return c


def test_selftest(engine_bin):
    p = subprocess.run([engine_bin, "selftest"], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr


def test_inputs_match_python(engine_bin):
    p = subprocess.run([engine_bin, "inputs"], capture_output=True, text=True, check=True)
    assert tuple(int(x, 16) for x in p.stdout.split()) == INPUT_VAR_MASKS


def _sat_check(c, box):
    """UNSAT miter against the 64-row specification; shared six primary vars."""
    from pysat.solvers import Solver
    clauses = []
    for i, n in enumerate(c.nodes, 7):
        for p in range(8):
            guard = [-(r + 1) if p & (4 >> s) else r + 1
                     for s, r in enumerate((n.a, n.b, n.c))]
            clauses.append(guard + [i if n.imm >> p & 1 else -i])
    diffs = []
    for k, target in enumerate(target_columns(box)):
        d = c.size + k + 1
        diffs.append(d)
        for row in range(64):
            guard = [-(j + 1) if INPUT_VAR_MASKS[j] >> row & 1 else j + 1 for j in range(6)]
            o = c.outputs[k] + 1
            lit = -o if target >> row & 1 else o
            clauses.extend([guard + [-d, lit], guard + [d, -lit]])
    clauses.append(diffs)
    with Solver(name="cadical195", bootstrap_with=clauses) as s:
        assert not s.solve(), "SAT equivalence counterexample"


def test_every_output_verifies(engine_bin, tmp_path):
    for box in range(1, 9):
        recs = synth(engine_bin, tmp_path, target_columns(box - 1), "--seed", 1, "--iters", 2,
                     "--beam", 2, "--lns-iters", 50, box=box, name=f"s{box}")
        cs = circuits(recs)
        assert cs, f"S{box}: no circuits"
        assert recs[-1]["kind"] == "done"
        for r in cs:
            assert r["box"] == box
            c = check_record(r, target_columns(box - 1))
            assert c.verify(box - 1)
        if box in (1, 4):
            _sat_check(Circuit.from_dict(cs[0]["circuit"]), box - 1)


def test_random_functions(engine_bin, tmp_path):
    rng = random.Random(2026)
    for i in range(5):
        targets = [rng.getrandbits(64) for _ in range(4)]
        recs = synth(engine_bin, tmp_path, targets, "--seed", i + 1, "--iters", 1, "--beam", 2,
                     "--lns-iters", 20, "--max-gates", 122, name=f"rand{i}")
        cs = circuits(recs)
        assert cs, f"random function {i}: no circuits"
        for r in cs:
            check_record(r, targets)


def test_determinism(engine_bin, tmp_path):
    t = target_columns(0)
    args = ["--iters", 2, "--beam", 3, "--lns-iters", 100]

    def strip(recs):
        return [{k: v for k, v in r.items() if k != "t"} for r in circuits(recs)]

    a = synth(engine_bin, tmp_path, t, "--seed", 1, *args, box=1, name="a")
    b = synth(engine_bin, tmp_path, t, "--seed", 1, *args, box=1, name="b")
    c = synth(engine_bin, tmp_path, t, "--seed", 2, *args, box=1, name="c")
    assert strip(a) == strip(b) and strip(a)
    assert {r["sig"] for r in circuits(a)} != {r["sig"] for r in circuits(c)}


def test_init_lns_monotone(engine_bin, tmp_path):
    c = Circuit.from_dict(json.loads((ROOT / "results/sat_baseline/s4_acc.json").read_text())["circuit"])
    g0 = c.lut_count()
    txt = tmp_path / "s4.txt"
    lines = ["outputs " + " ".join(map(str, c.outputs))]
    lines += [f"{n.a} {n.b} {n.c} {n.imm}" for n in c.nodes]
    txt.write_text("\n".join(lines) + "\n")
    recs = synth(engine_bin, tmp_path, target_columns(3), "--seed", 5, "--iters", 1, "--lns-iters", 300,
                 "--init", txt, box=4, name="init")
    cs = circuits(recs)
    assert cs and cs[0]["phase"] == "init" and cs[0]["gates"] == g0
    for r in cs:
        check_record(r, target_columns(3))
    assert min(r["gates"] for r in cs) <= g0


def test_smoke_quality(engine_bin, tmp_path):
    recs = synth(engine_bin, tmp_path, target_columns(3), "--seed", 7, "--seconds", 5, box=4, name="smoke")
    cs = circuits(recs)
    for r in cs:
        check_record(r, target_columns(3))
    assert min(r["gates"] for r in cs) <= 24
