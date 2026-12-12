# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

import random

import pytest

from desboxes import SBOXES, INPUT_VAR_MASKS, Circuit, target_columns
from desboxes.circuit import IMM_AND, IMM_MUX, IMM_XOR, lop3, shannon_baseline
from desboxes.sboxes import FULL, sbox_lookup


def test_sbox_rows_are_permutations():
    for s in SBOXES:
        assert len(s) == 4
        for row in s:
            assert sorted(row) == list(range(16))


def test_known_sbox_values():
    # FIPS 46-3: S1(0b011011) = 5 (row 1 = 0b01, col 13 = 0b1101).
    assert sbox_lookup(0, 0b011011) == 5
    assert sbox_lookup(0, 0) == 14
    assert sbox_lookup(7, 0b111111) == 11


def test_output_columns_balanced():
    # Every DES S-box output bit is balanced: 32 ones over 64 rows.
    for s in range(8):
        for col in target_columns(s):
            assert bin(col).count("1") == 32


def test_lop3_matches_nvidia_convention():
    a, b, c = 0xF0, 0xCC, 0xAA
    for imm in range(256):
        # Operands are 8-bit tables, so only the low byte is meaningful.
        assert lop3(a, b, c, imm) & 0xFF == imm
    assert IMM_MUX == 0xCA
    assert IMM_AND == 0xC0
    assert IMM_XOR == 0x3C


def test_lop3_random_against_pointwise():
    rng = random.Random(1)
    for _ in range(200):
        a, b, c = (rng.getrandbits(64) for _ in range(3))
        imm = rng.randrange(256)
        got = lop3(a, b, c, imm)
        for x in range(64):
            i = (((a >> x) & 1) << 2) | (((b >> x) & 1) << 1) | ((c >> x) & 1)
            assert (got >> x) & 1 == (imm >> i) & 1


@pytest.mark.parametrize("s", range(8))
def test_shannon_baseline_is_correct(s):
    c = shannon_baseline(s)
    assert c.verify(s)
    lut, peak, depth = c.cost()
    assert lut > 0 and peak > 0 and depth > 0
    # Compaction must preserve function and cost.
    cc = c.compacted()
    assert cc.verify(s)
    assert cc.cost() == c.cost()


def test_verify_rejects_wrong_circuit():
    c = shannon_baseline(0)
    c.outputs = [c.outputs[1], c.outputs[0], c.outputs[2], c.outputs[3]]
    assert not c.verify(0)
    assert c.verify(0, output_perm=(1, 0, 2, 3))


def test_cost_model_small_example():
    # out = (b1 ^ b2) & b3 written as two LOP3s vs one.
    two = Circuit()
    t = two.add(0, 1, 1, IMM_XOR)
    u = two.add(t, 2, 2, IMM_AND)
    two.outputs = [u, None, None, None]

    one = Circuit()
    imm = ((0xF0 ^ 0xCC) & 0xAA) & 0xFF
    v = one.add(0, 1, 2, imm)
    one.outputs = [v, None, None, None]

    assert two.output_tables()[0] == one.output_tables()[0]
    assert two.output_tables()[0] == (INPUT_VAR_MASKS[0] ^ INPUT_VAR_MASKS[1]) & INPUT_VAR_MASKS[2]
    assert one.cost() < two.cost()
    assert two.depth() == 2 and one.depth() == 1
    assert one.lut_count() == 1 and two.lut_count() == 2


def test_dead_code_is_free():
    c = Circuit()
    c.add(0, 1, 2, 0x96)  # dead
    live = c.add(3, 4, 5, 0x96)
    c.outputs = [live, None, None, None]
    assert c.lut_count() == 1


def test_peak_live_counts_registers():
    # Chain uses inputs one at a time: x = b1^b2, y = x^b3, ...
    c = Circuit()
    x = c.add(0, 1, 1, IMM_XOR)
    for i in range(2, 6):
        x = c.add(x, i, i, IMM_XOR)
    c.outputs = [x, None, None, None]
    # At start all 6 inputs live; each op consumes one input, so peak is 6.
    assert c.peak_live() == 6
    assert c.output_tables()[0] == FULL & (
        INPUT_VAR_MASKS[0] ^ INPUT_VAR_MASKS[1] ^ INPUT_VAR_MASKS[2]
        ^ INPUT_VAR_MASKS[3] ^ INPUT_VAR_MASKS[4] ^ INPUT_VAR_MASKS[5]
    )


def test_to_c_emits_code():
    code = shannon_baseline(0).to_c("s1")
    assert "lop3(" in code and "*out4 ^=" in code
