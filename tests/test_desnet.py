# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

import json
from pathlib import Path

import pytest

from desboxes import desnet, lutmap
from desboxes.circuit import Circuit

ROOT = Path(__file__).resolve().parent.parent


def best_circuits():
    asm = json.loads((ROOT / "results/cgp_s5s3/assembled.json").read_text())
    return [Circuit.from_dict(c) for c in asm["circuits"]]


def our_circuits():
    return [Circuit.from_dict(json.loads((ROOT / f"results/sat_baseline/s{s + 1}_acc.json").read_text())["circuit"])
            for s in range(8)]


@pytest.mark.parametrize("salt", [0, 0xABC])
def test_netlist_matches_reference(salt):
    net = desnet.build(best_circuits(), salt, rounds=4)
    assert desnet.check(net, salt, rounds=4, width=8)


def test_salt_swaps_e_entries():
    e = desnet.salted_e(1 | 1 << 11)
    assert e[0] == desnet.E[24] and e[24] == desnet.E[0]
    assert e[11] == desnet.E[35] and e[35] == desnet.E[11]
    assert e[1:11] == desnet.E[1:11]


@pytest.mark.parametrize("circuits", [best_circuits, our_circuits])
def test_map_and_eliminate_preserve_function(circuits):
    net = desnet.build(circuits(), 0, rounds=4)
    mapped = lutmap.mapped_netlist(net, lutmap.map_netlist(net))
    assert desnet.check(mapped, 0, rounds=4, width=8)
    for kw in ({}, {"limit": 5}, {"max_consumers": 2},
               {"select": lambda i, cs: i % 3 == 0}):
        opt = lutmap.eliminate(mapped, **kw)
        assert desnet.check(opt, 0, rounds=4, width=8)
        assert len(opt.gates) <= len(mapped.gates) <= len(net.gates)


def test_eliminate_saves_on_full_iteration():
    net = desnet.build(best_circuits(), 0)
    opt = lutmap.eliminate(lutmap.mapped_netlist(net, lutmap.map_netlist(net)))
    assert len(opt.gates) == 3464
    assert len(opt.gates) < len(net.gates)
