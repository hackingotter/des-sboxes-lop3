# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""ctypes boundary for the fixed-size C11 CGP genotype (one call per trial)."""
import ctypes as C
import random
import os
from pathlib import Path
from .circuit import Circuit, LOP3
from .resynth import normalize, score
from .sboxes import INPUT_VAR_MASKS, target_columns

ROOT = Path(__file__).resolve().parents[1]
N = 40
class Gate(C.Structure):
    _fields_ = [('r', C.c_int * 3), ('imm', C.c_int)]
class Program(C.Structure):
    _fields_ = [('g', Gate * N), ('out', C.c_int * 4)]
class Fitness(C.Structure):
    _fields_ = [('e', C.c_int * 4), ('gates', C.c_int), ('ctx', C.c_int),
                ('pat', C.c_uint64), ('fun', C.c_uint64), ('wire', C.c_uint64), ('live', C.c_uint64)]
class Stats(C.Structure):
    _fields_ = [(k, C.c_uint64) for k in ('iterations', 'evaluations', 'neutral', 'returns',
                 'excursions', 'functions', 'transitions', 'novel_ties', 'retained_ties', 'repair_calls', 'hash_saturated')] + [('cpu', C.c_double), ('found', C.c_int), ('bestfit', Fitness),
                 ('best_cpu', C.c_double), ('best_iter', C.c_uint64)]

def library():
    lib = C.CDLL(os.environ.get('DESBOXES_CGP_LIBRARY', str(ROOT / 'build/cgp.so')))
    ptr = C.POINTER(Program); words = C.POINTER(C.c_uint64)
    lib.cgp_sim.argtypes = [ptr, words, words]
    lib.cgp_mutate.argtypes = [ptr, C.c_uint64]
    lib.cgp_repair.argtypes = [ptr, words, words, C.c_uint64]
    lib.cgp_run.argtypes = [ptr, ptr, words, words, C.c_uint64, C.c_double, C.c_int, C.POINTER(Stats)]
    return lib

def words(values):
    return (C.c_uint64 * len(values))(*values)

def genotype(c=None, seed=1):
    rng = random.Random(seed); p = Program()
    if c is not None and len(c.nodes) > N:
        raise ValueError('seed exceeds genotype capacity')
    for i in range(N):
        node = c.nodes[i] if c and i < len(c.nodes) else LOP3(*(rng.randrange(i+6) for _ in range(3)), rng.randrange(256))
        p.g[i] = Gate((C.c_int * 3)(node.a, node.b, node.c), node.imm)
    p.out[:] = c.outputs if c else [rng.randrange(6, N+6) for _ in range(4)]
    return p

def circuit(p):
    c = Circuit()
    for g in p.g:
        c.add(*g.r, g.imm)
    c.outputs = list(p.out)
    return normalize(c)

def run(p, box, seed, seconds, mode):
    best = Program(); st = Stats(); lib = library()
    if mode == 2 and not hasattr(lib, 'cgp_climb_info'):
        raise RuntimeError('rebuild the CGP library for mode 2 (climb)')
    lib.cgp_run(C.byref(p), C.byref(best), words(INPUT_VAR_MASKS), words(target_columns(box)),
                      seed+1, seconds, mode, C.byref(st))
    rec = {k: getattr(st, k) for k, _ in Stats._fields_ if k != 'bestfit'}
    # Mode 2: errors of the minimum-total-error circuit reached when no exact one was found.
    rec['errors'] = list(st.bestfit.e)
    if mode == 2 and hasattr(lib, 'cgp_climb_info'):
        cpu, iters = C.c_double(), C.c_uint64()
        lib.cgp_climb_info(C.byref(cpu), C.byref(iters))
        rec['climb_cpu'] = cpu.value if cpu.value >= 0 else None
        rec['climb_iters'] = iters.value if cpu.value >= 0 else None
    if st.found:
        c = circuit(best)
        if not c.verify(box):
            raise RuntimeError('C returned incorrect result')
        assert (c.lut_count(), score(c, 'ctx').ops) == (st.bestfit.gates, st.bestfit.ctx)
        rec.update(circuit=c.to_dict(), gates=c.lut_count(), ctx=score(c, 'ctx').ops)
    return rec
