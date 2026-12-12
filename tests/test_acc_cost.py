# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

import json
import random
import re
from pathlib import Path

from desboxes.circuit import IMM_XOR, Circuit, flip_operand, lop3, lop3_support
from desboxes.sboxes import FULL, INPUT_VAR_MASKS, target_columns

ASSEMBLED = Path(__file__).parent.parent / "results" / "cgp_s5s3" / "assembled.json"


def run_vlut3_body(body: str, outs: list) -> list:
    """Tiny interpreter for the code emitted by Circuit.to_vlut3()."""
    env = {f"a{i + 1}": m for i, m in enumerate(INPUT_VAR_MASKS)}
    for k in range(4):
        env[f"*out{k + 1}"] = outs[k]
    for line in body.splitlines():
        line = line.strip()
        if not line or line.startswith("/*"):
            continue
        m = re.fullmatch(r"vtype (\w+) = vlut3\((\w+), (\w+), (\w+), 0x(\w\w)\);", line)
        if m:
            d, a, b, c, imm = m.groups()
            env[d] = lop3(env[a], env[b], env[c], int(imm, 16))
            continue
        m = re.fullmatch(r"\*(out\d) = vlut3\(\*out\d, (\w+), (\w+), 0x(\w\w)\);", line)
        if m:
            o, u, v, imm = m.groups()
            env["*" + o] = lop3(env["*" + o], env[u], env[v], int(imm, 16))
            continue
        m = re.fullmatch(r"vxor\(\*(out\d), \*out\d, (\w+)\);", line)
        if m:
            o, x = m.groups()
            env["*" + o] ^= env[x]
            continue
        raise AssertionError(f"unparsed line: {line}")
    return [env[f"*out{k + 1}"] for k in range(4)]


def test_support_and_flip():
    assert lop3_support(0xF0) == (True, False, False)
    assert lop3_support(0x3C) == (True, True, False)
    assert lop3_support(0x96) == (True, True, True)
    rng = random.Random(3)
    for _ in range(100):
        imm = rng.randrange(256)
        a, b, c = (rng.getrandbits(64) for _ in range(3))
        assert lop3(~a & FULL, b, c, imm) == lop3(a, b, c, flip_operand(imm, 0))
        assert lop3(a, ~b & FULL, c, imm) == lop3(a, b, c, flip_operand(imm, 1))
        assert lop3(a, b, ~c & FULL, imm) == lop3(a, b, c, flip_operand(imm, 2))


def test_assembled_acc_matches_headline():
    cs = [Circuit.from_dict(c) for c in json.loads(ASSEMBLED.read_text())["circuits"]]
    assert sum(c.lut_count() for c in cs) == 158
    assert sum(c.acc_count() for c in cs) <= 185


def test_fusable_output_detected_and_emitted():
    # x1 = b1 ^ b2 (2-input), other outputs = 3-input parity, x4 reused internally.
    c = Circuit()
    x1 = c.add(0, 1, 1, IMM_XOR)
    x2 = c.add(0, 1, 2, 0x96)
    x3 = c.add(3, 4, 5, 0x96)
    x4 = c.add(3, 4, 4, IMM_XOR)
    y = c.add(x4, 5, 5, IMM_XOR)  # uses x4 -> x4 not fusable
    c.outputs = [x1, x2, x3, y]
    # y = b4^b5^b6 depends on 2 wires (x4, b6) and has no other use -> fusable.
    assert c.fusable_outputs() == [True, False, False, True]
    assert c.acc_count() == c.lut_count() + 2

    rng = random.Random(7)
    outs = [rng.getrandbits(64) for _ in range(4)]
    got = run_vlut3_body(c.to_vlut3(), outs)
    tt = c.output_tables()
    assert got == [outs[k] ^ tt[k] for k in range(4)]


def test_vlut3_emission_roundtrip_on_assembled():
    rng = random.Random(11)
    cs = [Circuit.from_dict(c) for c in json.loads(ASSEMBLED.read_text())["circuits"]]
    for s, c in enumerate(cs):
        outs = [rng.getrandbits(64) for _ in range(4)]
        got = run_vlut3_body(c.to_vlut3(), outs)
        T = target_columns(s)
        assert got == [outs[k] ^ T[k] for k in range(4)], f"S{s + 1}"
