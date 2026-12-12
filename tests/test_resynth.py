# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

import random

from desboxes.circuit import IMM_AND, IMM_XOR, Circuit
from desboxes.circuit import shannon_baseline
from desboxes.resynth import (
    make_window,
    normalize,
    optimize,
    random_window,
    splice,
    synthesize,
)


def test_synthesize_collapses_two_gates_into_one():
    # x = (b1 ^ b2) & b3 as two gates -> window of 2 gates, 3 inputs -> 1 gate.
    c = Circuit()
    t = c.add(0, 1, 1, IMM_XOR)
    u = c.add(t, 2, 2, IMM_AND)
    c.outputs = [u, u, u, u]  # all outputs same just to have a full circuit
    c = normalize(c)
    win = make_window(c, set(range(6, c.size)), c.simulate())
    sol = synthesize(win, 1)
    assert sol
    new = splice(c, win, *sol)
    assert new.lut_count() == 1
    assert new.output_tables() == c.output_tables()


def test_unsat_when_too_few_gates():
    # 3-input parity of 5 inputs needs >= 2 LOP3s.
    c = Circuit()
    t = c.add(0, 1, 2, 0x96)
    u = c.add(t, 3, 4, 0x96)
    c.outputs = [u] * 4
    c = normalize(c)
    win = make_window(c, set(range(6, c.size)), c.simulate())
    assert synthesize(win, 1) is False


def test_zero_gate_replacement():
    # v = (b^c^a) ^ (b^c) = a: the whole window collapses to a wire.
    c = Circuit()
    t = c.add(1, 2, 2, IMM_XOR)
    u = c.add(t, 0, 0, IMM_XOR)
    v = c.add(u, t, t, IMM_XOR)
    w = c.add(v, 3, 3, IMM_AND)
    c.outputs = [w] * 4
    c = normalize(c)
    win = make_window(c, {6, 7, 8}, c.simulate())
    sol = synthesize(win, 0)
    assert sol
    new = splice(c, win, *sol)
    assert new.lut_count() == 1
    assert new.output_tables() == c.output_tables()


def test_two_input_window_is_padded_and_solvable():
    # (a ^ b) & b == ~a & b: two gates over two inputs -> one gate.
    c = Circuit()
    t = c.add(0, 1, 1, IMM_XOR)
    u = c.add(t, 1, 1, IMM_AND)
    c.outputs = [u] * 4
    c = normalize(c)
    win = make_window(c, {6, 7}, c.simulate())
    assert len(win.inputs) >= 3
    sol = synthesize(win, 1)
    assert sol
    new = splice(c, win, *sol)
    assert new.lut_count() == 1
    assert new.output_tables() == c.output_tables()
    assert random_window(c, random.Random(0), 2, 9, c.simulate()) is not None


def test_fusion_not_requested_when_output_has_external_consumers():
    c = Circuit()
    t = c.add(0, 1, 1, IMM_XOR)
    u = c.add(t, 2, 2, IMM_XOR)
    v = c.add(t, 3, 3, IMM_XOR)  # outside the window, consumes t
    c.outputs = [t, u, v, 5]
    c = normalize(c)
    win = make_window(c, {6, 7}, c.simulate())
    assert win.fusion_ok == [False, True]


def test_fusion_ok_requires_single_circuit_output():
    c = Circuit()
    t = c.add(0, 1, 2, 0x96)
    c.outputs = [t, t, 3, 4]
    c = normalize(c)
    win = make_window(c, {6}, c.simulate())
    assert win.fusion_ok == [False]


def test_all_256_single_gate_functions_with_and_without_fusion():
    from itertools import product

    from desboxes.circuit import lop3_support
    from desboxes.resynth import Window

    rows = list(product((0, 1), repeat=3))
    for imm in range(256):
        win = Window([6], [0, 1, 2], [6], rows, [((imm >> i) & 1,) for i in range(8)],
                     [False], {6: [0]}, [True])
        assert synthesize(win, 1, conf_budget=1000), imm
        fused = synthesize(win, 1, fuse={0}, conf_budget=1000)
        assert bool(fused) == (sum(lop3_support(imm)) <= 2), imm


def test_optimize_shrinks_shannon_baseline_and_stays_correct():
    c = shannon_baseline(0)
    before = c.acc_count()
    best = optimize(c, 0, seconds=4, rng=random.Random(0), log=lambda *_: None)
    assert best.verify(0)
    assert best.acc_count() < before
