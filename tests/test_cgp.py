# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

import ctypes as C
import subprocess
import pytest
from desboxes.cgp import library, genotype, circuit, words, Program, run
from desboxes.circuit import Circuit
from desboxes.sboxes import INPUT_VAR_MASKS, target_columns

@pytest.fixture(scope='module', autouse=True)
def build():
    subprocess.run(['make','-C','cgp'],check=True)

def test_simulator():
    lib=library()
    for seed in range(100):
        p=genotype(seed=seed); v=words([0]*46)
        lib.cgp_sim(C.byref(p),words(INPUT_VAR_MASKS),v)
        raw=Circuit.from_dict({'nodes':[[*g.r,g.imm] for g in p.g], 'outputs':list(p.out)})
        assert list(v)==raw.simulate()

def test_mutation_acyclic():
    p=genotype();lib=library()
    for seed in range(1,10001):
        lib.cgp_mutate(C.byref(p),seed)
        assert all(0<=r<i+6 for i,g in enumerate(p.g) for r in g.r)
        assert all(0<=o<46 for o in p.out)

def test_repair_no_false_results():
    lib=library()
    for seed in range(30):
        p=genotype(seed=seed)
        ok=lib.cgp_repair(C.byref(p),words(INPUT_VAR_MASKS),words(target_columns(seed%8)),seed+1)
        assert bool(ok)==circuit(p).verify(seed%8)
        rec=run(p,seed%8,seed,.005,1)
        if rec['found']: assert Circuit.from_dict(rec['circuit']).verify(seed%8)

def test_exact_seed_scores():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from net_kernel import load_sets
    sets = load_sets()
    for island in ('ours', 'best'):
        for box,c in enumerate(sets[island]):
            rec=run(genotype(c),box,1,.002,1)
            assert rec['found']


def test_checkpoint_resume(tmp_path, monkeypatch):
    # Accelerate only the checkpoint interval, leaving the search code unchanged.
    import os
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    src = (root / 'cgp/core.c').read_text().replace('next_save=60', 'next_save=.02').replace('elapsed+60', 'elapsed+.02')
    source = tmp_path / 'core.c'; source.write_text(src)
    lib = tmp_path / 'cgp.so'
    subprocess.run(['cc', '-O2', '-std=c11', '-Wall', '-Wextra', '-Werror', '-shared', '-fPIC', str(source), '-o', str(lib)], check=True)
    monkeypatch.setenv('DESBOXES_CGP_LIBRARY', str(lib))
    checkpoint = tmp_path / 'trial.state'
    monkeypatch.setenv('DESBOXES_CGP_CHECKPOINT', str(checkpoint))
    import sys
    sys.path.insert(0, str(root/'scripts'))
    from net_kernel import load_sets
    p = genotype(load_sets()['ours'][3])
    a = run(p, 3, 7, .07, 1)
    assert checkpoint.stat().st_size > 1_000_000
    b = run(p, 3, 7, .14, 1)
    assert b['cpu'] >= .14 and b['iterations'] > a['iterations']
    assert b['neutral'] >= a['neutral']
    assert b['ctx'] <= a['ctx']
    assert Circuit.from_dict(b['circuit']).verify(3)


def test_climb_mode(monkeypatch):
    # Mode 2 turns a broken incumbent (one output gate's immediate flipped) into an exact
    # circuit; a random genotype that stays inexact reports its minimum error, not its start.
    import json
    from pathlib import Path
    from desboxes.resynth import normalize
    root = Path(__file__).resolve().parents[1]
    c = normalize(Circuit.from_dict(json.loads((root / 'results/cgp_s5s3/assembled.json').read_text())['circuits'][3]))
    monkeypatch.setenv('DESBOXES_CGP_SLACK', str(30 - c.lut_count()))
    p = genotype(c, 7)
    p.g[p.out[0] - 6].imm ^= 0x5A
    assert not circuit(p).verify(3)
    rec = run(p, 3, 1, .5, 2)
    assert rec['found'] and rec['climb_cpu'] is not None and rec['gates'] <= 30
    assert Circuit.from_dict(rec['circuit']).verify(3)
    p = genotype(seed=5)
    start = sum(bin(x ^ y).count('1') for x, y in zip(circuit(p).output_tables(), target_columns(3)))
    monkeypatch.setenv('DESBOXES_CGP_MAX_ITERS', '2000')
    rec = run(p, 3, 1, 10, 2)
    assert rec['found'] or sum(rec['errors']) < start
