# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

import random
from itertools import product

from desboxes.circuit import Circuit, lop3
from desboxes.desnet import Netlist
from desboxes.large_search import lut, patterns, cegis, mismatches, net_window, net_splice
from desboxes.resynth import Window, make_window, normalize, synthesize, splice


def test_arbitrary_width_lut_and_patterns():
    rng = random.Random(3)
    for imm in range(256):
        abc = [rng.getrandbits(64) for _ in range(3)]
        assert lut(*abc, imm, (1<<64)-1) == lop3(*abc, imm)
    pats = patterns(9)
    for j, p in enumerate(pats):
        assert all((p>>t)&1 == (t>>j)&1 for t in range(512))
    for imm in range(256):
        result = lut(*pats[:3], imm, (1<<512)-1)
        assert all((result>>t)&1 == (imm >> (((t&1)<<2)|((t&2))|((t&4)>>2)))&1 for t in range(512))


def test_cegis_all_single_gate_functions():
    rows = list(product((0, 1), repeat=3))
    for imm in range(256):
        win = Window([6], [0, 1, 2], [6], rows,
                     [((imm>>i)&1,) for i in range(8)], [False], {}, [False])
        sol = cegis(win, 1, initial=2)
        assert sol and not mismatches(win, sol)


def test_cegis_unsat_and_compact_agree():
    c = Circuit()
    x = c.add(0,1,2,0x96)
    y = c.add(x,3,4,0x96)
    c.outputs = [y]*4
    win = make_window(c, {6,7}, c.simulate())
    assert cegis(win,1) is False
    for compact in (False,True):
        sol = synthesize(win,2,compact=compact)
        assert sol and splice(c,win,*sol).output_tables()==c.output_tables()


def test_whole_frontier_and_splice_polarity():
    net = Netlist()
    a = net.add(0,1,1,0x3c,'acc')
    b = net.add(a,2,2,0x3c,'key')
    c = net.add(b,3,3,0x3c,'sbox')
    net.outputs = [c]*64
    win = net_window(net,{a,b})
    assert win and len(win.rows_in)==8
    sol = cegis(win,1)
    assert sol and not mismatches(win,sol)
    new = net_splice(net,win,sol)
    assert len(new.gates)==2
    rng=random.Random(7)
    for _ in range(8):
        leaves=[rng.getrandbits(32) for _ in range(120)]
        oldv=net.simulate(leaves,0xffffffff)
        newv=new.simulate(leaves,0xffffffff)
        assert [oldv[o] for o in net.outputs]==[newv[o] for o in new.outputs]
    assert net_window(net,{a,c}) is None
