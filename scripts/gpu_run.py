# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""Time cubins from gpu_build.py on the local GPU (stdlib only: ctypes + the
CUDA driver API, so no compiler or numpy is needed on the GPU machine).

All kernels get the same random keys. For each kernel: occupancy, registers,
median time per launch, crypts/s (32 keys per thread, 25 DES iterations
each), a SHA-256 of the whole output buffer (every kernel computes the same
function, so all digests must match), and the outputs of a few sample
sections for checking against the Python DES reference.

  python gpu_run.py <dir with manifest.json> [--gws 1048576] [--reps 15]
Writes <dir>/results.json.
"""

import argparse
import ctypes as C
import hashlib
import json
import os
import random
import statistics
import sys
import time

cu = C.WinDLL("nvcuda.dll") if os.name == "nt" else C.CDLL("libcuda.so.1")


def ck(r, what=""):
    if r != 0:
        s = C.c_char_p()
        cu.cuGetErrorString(r, C.byref(s))
        raise RuntimeError(f"{what}: CUDA error {r} {s.value}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--gws", type=int, default=384 * 2730)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--warmup", type=float, default=10.0)
    ap.add_argument("--block", type=int, default=64, help="block size when WGS=0")
    ap.add_argument("--sustain", type=float, default=0.0,
                    help="per kernel, run back-to-back launches for this many "
                         "seconds and report effective sustained Mc/s")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    man = json.load(open(os.path.join(a.dir, "manifest.json")))
    if a.only:
        man = [m for m in man if any(o in m["name"] for o in a.only)]

    ck(cu.cuInit(0), "init")
    dev = C.c_int()
    ck(cu.cuDeviceGet(C.byref(dev), 0))
    name = C.create_string_buffer(256)
    cu.cuDeviceGetName(name, 256, dev)
    sms = C.c_int()
    cu.cuDeviceGetAttribute(C.byref(sms), 16, dev)  # MULTIPROCESSOR_COUNT
    ctx = C.c_void_p()
    ck(cu.cuCtxCreate_v2(C.byref(ctx), 0, dev), "ctx")
    print(f"{name.value.decode()}  SMs={sms.value}  gws={a.gws}", flush=True)

    gws = a.gws
    nk, nh = 56 * gws, 64 * gws
    keys = (C.c_uint32 * nk).from_buffer_copy(os.urandom(4 * nk))
    hashes = (C.c_uint32 * nh)()
    dk, dh = C.c_uint64(), C.c_uint64()
    ck(cu.cuMemAlloc_v2(C.byref(dk), C.c_size_t(4 * nk)), "alloc")
    ck(cu.cuMemAlloc_v2(C.byref(dh), C.c_size_t(4 * nh)), "alloc")
    ck(cu.cuMemcpyHtoD_v2(dk, keys, C.c_size_t(4 * nk)), "h2d")
    samples = sorted({0, 1, 12345 % gws, gws // 2 + 7, gws - 1})
    out = {"device": name.value.decode(), "sms": sms.value, "gws": gws,
           "samples": {s: [keys[s + i * gws] for i in range(56)] for s in samples},
           "results": []}
    e0, e1 = C.c_void_p(), C.c_void_p()
    cu.cuEventCreate(C.byref(e0), 0)
    cu.cuEventCreate(C.byref(e1), 0)

    kernels = []
    for m in man:
        mod, fn = C.c_void_p(), C.c_void_p()
        ck(cu.cuModuleLoad(C.byref(mod), os.path.join(a.dir, m["cubin"]).encode()), m["name"])
        ck(cu.cuModuleGetFunction(C.byref(fn), mod, m["func"].encode()), m["name"])
        block = m["wgs"] or a.block
        assert gws % block == 0
        regs, occ = C.c_int(), C.c_int()
        cu.cuFuncGetAttribute(C.byref(regs), 4, fn)  # NUM_REGS
        ck(cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(C.byref(occ), fn, block, C.c_size_t(0)))
        kernels.append((m, fn, block, regs.value, occ.value))
    args = (C.c_void_p * 2)(C.cast(C.pointer(dk), C.c_void_p), C.cast(C.pointer(dh), C.c_void_p))

    def launch(k):
        m, fn, block = k[:3]
        ck(cu.cuLaunchKernel(fn, gws // block, 1, 1, block, 1, 1, 0, None, args, None), m["name"])

    def timed(k):
        cu.cuEventRecord(e0, None)
        launch(k)
        cu.cuEventRecord(e1, None)
        ck(cu.cuEventSynchronize(e1))
        ms = C.c_float()
        cu.cuEventElapsedTime(C.byref(ms), e0, e1)
        return ms.value

    t_end = time.time() + a.warmup  # bring clocks up to steady state
    while time.time() < t_end:
        for k in kernels:
            launch(k)
        ck(cu.cuCtxSynchronize())
    times = {k[0]["name"]: [] for k in kernels}
    rng = random.Random(1)
    for rnd in range(a.rounds):
        order = list(kernels)
        rng.shuffle(order)
        for k in order:
            launch(k)
            ck(cu.cuCtxSynchronize())
            times[k[0]["name"]] += [timed(k) for _ in range(a.reps)]
        print(f"round {rnd + 1}/{a.rounds}", flush=True)
    sustained = {}
    if a.sustain > 0:
        for k in kernels:
            m = k[0]
            first = timed(k)  # cold-clock launch
            t0 = time.time()
            n = 0
            while time.time() - t0 < a.sustain:
                launch(k)
                n += 1
            ck(cu.cuCtxSynchronize())
            elapsed = time.time() - t0
            last = timed(k)  # warm-clock launch
            mcs = n * gws * 32 / elapsed / 1e6
            sustained[m["name"]] = {"n": n, "elapsed": elapsed, "mcrypts": mcs,
                                    "first_ms": first, "last_ms": last}
            print(f"sustain {m['name']:20} {n:6} launches in {elapsed:5.1f}s = "
                  f"{mcs:8.2f} Mc/s  (launch {first:.2f}->{last:.2f} ms)", flush=True)

    for k in kernels:
        m, fn, block, regs, occ = k
        cu.cuMemsetD32_v2(dh, 0, C.c_size_t(nh))
        launch(k)
        ck(cu.cuMemcpyDtoH_v2(hashes, dh, C.c_size_t(4 * nh)), "d2h")
        ts = times[m["name"]]
        t = statistics.median(ts)
        r = {**m, "rt_regs": regs, "blocks_per_sm": occ, "warps_per_sm": occ * block // 32,
             "ms": t, "ms_min": min(ts), "ms_all": ts, "mcrypts": gws * 32 / t / 1e3,
             "digest": hashlib.sha256(bytes(hashes)).hexdigest()[:16],
             "sample_out": {s: [hashes[i * gws + s] for i in range(64)] for s in samples},
             "sustained": sustained.get(m["name"])}
        out["results"].append(r)
    for r in sorted(out["results"], key=lambda r: r["ms"]):
        print(f"{r['name']:24} regs {r['rt_regs']:3} warps/SM {r['warps_per_sm']:2} "
              f"{r['ms']:8.3f} ms (min {r['ms_min']:.3f})  {r['mcrypts']:8.2f} Mc/s  {r['digest']}",
              flush=True)
    json.dump(out, open(os.path.join(a.dir, "results.json"), "w"))


if __name__ == "__main__":
    main()
