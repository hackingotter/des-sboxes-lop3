# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""GPU verifier & benchmark for all DES1 optimization variants (single-entry & multi-entry banks).

Stdlib-only ctypes CUDA-driver runner (runs on Windows RTX 2080 Super).
  python des1_opt_bench.py <bundle_dir> <out.json>
"""
import argparse
import ctypes as C
import json
import os
import time
from pathlib import Path
from statistics import median

cu = C.WinDLL("nvcuda.dll") if os.name == "nt" else C.CDLL("libcuda.so.1")


def ck(r, what=""):
    if r != 0:
        s = C.c_char_p()
        cu.cuGetErrorString(r, C.byref(s))
        raise RuntimeError(f"{what}: CUDA {r} {s.value}")


def setup():
    ck(cu.cuInit(0), "init")
    dev, ctx, stream = C.c_int(), C.c_void_p(), C.c_void_p()
    ck(cu.cuDeviceGet(C.byref(dev), 0), "dev")
    ck(cu.cuCtxCreate_v2(C.byref(ctx), 0, dev), "ctx")
    ck(cu.cuStreamCreate(C.byref(stream), 1), "stream")
    name = C.create_string_buffer(256)
    cu.cuDeviceGetName(name, 256, dev)
    return ctx, stream, name.value.decode()


def load_funcs(img_buf, func_names, funcload):
    mod = C.c_void_p()
    ck(cu.cuModuleLoadData(C.byref(mod), img_buf), "load")
    fns = []
    for name in func_names:
        fn = C.c_void_p()
        ck(cu.cuModuleGetFunction(C.byref(fn), mod, name.encode()), "getfn")
        if funcload:
            r = funcload(fn)
            if r != 500:  # CUDA_ERROR_NOT_FOUND on shimmed/vGPU libcuda
                ck(r, "funcload")
        fns.append(fn)
    return mod, fns


def run_verify_one(fn, gws, block, stream, d_cnt, d_hits, max_hits):
    zero = C.c_uint32(0)
    max_h = C.c_uint32(max_hits)
    params = (C.c_void_p * 3)(C.addressof(d_cnt), C.addressof(d_hits), C.addressof(max_h))
    ck(cu.cuMemcpyHtoDAsync_v2(d_cnt, C.byref(zero), C.c_size_t(4), stream), "z")
    ck(cu.cuLaunchKernel(fn, gws // block, 1, 1, block, 1, 1, 0, stream, params, None), "l")
    ck(cu.cuStreamSynchronize(stream), "s")
    cnt = C.c_uint32()
    ck(cu.cuMemcpyDtoH_v2(C.byref(cnt), d_cnt, C.c_size_t(4)), "rc")
    n = min(cnt.value, max_hits)
    hits = []
    if n:
        buf = (C.c_uint32 * (2 * n))()
        ck(cu.cuMemcpyDtoH_v2(buf, d_hits, C.c_size_t(8 * n)), "rh")
        for i in range(n):
            sec, mask = int(buf[2 * i]), int(buf[2 * i + 1])
            for lane in range(32):
                if (mask >> lane) & 1:
                    hits.append([sec, lane])
    hits.sort()
    return hits


def bench_compute(fns, gws, keys_per_slab, block, stream, d_cnt, d_hits, max_hits, sustain_s=5.0):
    zero = C.c_uint32(0)
    max_h = C.c_uint32(max_hits)
    params = (C.c_void_p * 3)(C.addressof(d_cnt), C.addressof(d_hits), C.addressof(max_h))
    n_e = len(fns)
    # Warmup
    for fn in fns:
        ck(cu.cuMemcpyHtoDAsync_v2(d_cnt, C.byref(zero), C.c_size_t(4), stream), "z")
        ck(cu.cuLaunchKernel(fn, gws // block, 1, 1, block, 1, 1, 0, stream, params, None), "w")
    ck(cu.cuStreamSynchronize(stream), "ws")

    # Individual bank rounds (all n_e entries back-to-back)
    times = []
    for _ in range(6):
        ck(cu.cuMemcpyHtoDAsync_v2(d_cnt, C.byref(zero), C.c_size_t(4), stream), "z")
        ck(cu.cuStreamSynchronize(stream), "s0")
        t0 = time.perf_counter()
        for fn in fns:
            ck(cu.cuLaunchKernel(fn, gws // block, 1, 1, block, 1, 1, 0, stream, params, None), "l")
        ck(cu.cuStreamSynchronize(stream), "s1")
        times.append(time.perf_counter() - t0)

    # Sustained window
    ck(cu.cuMemcpyHtoDAsync_v2(d_cnt, C.byref(zero), C.c_size_t(4), stream), "z")
    ck(cu.cuStreamSynchronize(stream), "ss0")
    t_start = time.perf_counter()
    n_banks = 0
    sync_every = 4 if (keys_per_slab * n_e) >= (1 << 28) else 16
    while True:
        for fn in fns:
            ck(cu.cuLaunchKernel(fn, gws // block, 1, 1, block, 1, 1, 0, stream, params, None), "ls")
        n_banks += 1
        if n_banks % sync_every == 0:
            ck(cu.cuStreamSynchronize(stream), "ss")
            if time.perf_counter() - t_start >= sustain_s:
                break
    ck(cu.cuStreamSynchronize(stream), "sse")
    t_sust = time.perf_counter() - t_start

    keys_bank = keys_per_slab * n_e
    return {
        "block": block,
        "med_ms": median(times) * 1e3,
        "med_gdes": keys_bank / median(times) / 1e9,
        "sust_gdes": (keys_bank * n_banks) / t_sust / 1e9,
        "n_banks": n_banks,
        "t_sust": t_sust,
    }


def bench_turnover(img_bufs, func_names, gws, keys_per_slab, block, stream,
                   d_cnt, d_hits, max_hits, reps, funcload):
    zero = C.c_uint32(0)
    max_h = C.c_uint32(max_hits)
    params = (C.c_void_p * 3)(C.addressof(d_cnt), C.addressof(d_hits), C.addressof(max_h))
    n_e = len(func_names)
    keys_bank = keys_per_slab * n_e

    rows = []
    for i in range(reps + 3):
        buf = img_bufs[i % len(img_bufs)]
        t0 = time.perf_counter()
        mod = C.c_void_p()
        ck(cu.cuModuleLoadData(C.byref(mod), buf), "load")
        t1 = time.perf_counter()
        fns = []
        for nm in func_names:
            fn = C.c_void_p()
            ck(cu.cuModuleGetFunction(C.byref(fn), mod, nm.encode()), "getfn")
            if funcload:
                r = funcload(fn)
                if r != 500:
                    ck(r, "fl")
            fns.append(fn)
        t2 = time.perf_counter()
        ck(cu.cuMemcpyHtoDAsync_v2(d_cnt, C.byref(zero), C.c_size_t(4), stream), "z")
        for fn in fns:
            ck(cu.cuLaunchKernel(fn, gws // block, 1, 1, block, 1, 1, 0, stream, params, None), "l")
        ck(cu.cuStreamSynchronize(stream), "s")
        t3 = time.perf_counter()
        ck(cu.cuModuleUnload(mod), "u")
        t4 = time.perf_counter()
        if i >= 3:
            rows.append([t1 - t0, t2 - t1, t3 - t2, t4 - t3])

    med_ph = [median(r[k] for r in rows) for k in range(4)]
    serial_gdes = keys_bank / sum(med_ph) / 1e9

    # Pipelined (overlap next bank's load+getfn with current bank's GPU execution)
    mod_cur, fns_cur = load_funcs(img_bufs[0], func_names, funcload)
    for fn in fns_cur:
        ck(cu.cuLaunchKernel(fn, gws // block, 1, 1, block, 1, 1, 0, stream, params, None), "w")
    ck(cu.cuStreamSynchronize(stream), "ws")
    t_p0 = time.perf_counter()
    for i in range(reps):
        ck(cu.cuMemcpyHtoDAsync_v2(d_cnt, C.byref(zero), C.c_size_t(4), stream), "z")
        for fn in fns_cur:
            ck(cu.cuLaunchKernel(fn, gws // block, 1, 1, block, 1, 1, 0, stream, params, None), "lp")
        mod_nxt, fns_nxt = load_funcs(img_bufs[(i + 1) % len(img_bufs)], func_names, funcload)
        ck(cu.cuStreamSynchronize(stream), "sp")
        ck(cu.cuModuleUnload(mod_cur), "up")
        mod_cur, fns_cur = mod_nxt, fns_nxt
    t_pipe = time.perf_counter() - t_p0
    ck(cu.cuModuleUnload(mod_cur), "upe")

    return {
        "serial_phase_ms": [x * 1e3 for x in med_ph],
        "serial_gdes": serial_gdes,
        "pipelined_gdes": (keys_bank * reps) / t_pipe / 1e9,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()

    man = json.loads((a.bundle / "manifest.json").read_text())
    ctx, stream, dev_name = setup()
    funcload = getattr(cu, "cuFuncLoad", None)
    max_hits = 4096
    d_cnt, d_hits = C.c_uint64(), C.c_uint64()
    ck(cu.cuMemAlloc_v2(C.byref(d_cnt), C.c_size_t(4)), "alloc cnt")
    ck(cu.cuMemAlloc_v2(C.byref(d_hits), C.c_size_t(8 * max_hits)), "alloc hits")

    rep = {"device": dev_name, "verify": [], "bench": []}
    try:
        print(f"Device: {dev_name}", flush=True)
        for vc in man["verify"]:
            buf = C.create_string_buffer((a.bundle / vc["cubin"]).read_bytes())
            mod, fns = load_funcs(buf, [e["func"] for e in vc["entries"]], funcload)
            e_res = []
            for fn, em in zip(fns, vc["entries"]):
                hits = run_verify_one(fn, vc["gws_threads"], 128, stream, d_cnt, d_hits, max_hits)
                found = [em["planted_section"], em["planted_lane"]] in hits
                e_res.append({"func": em["func"], "found_planted": found, "hits": hits})
            ck(cu.cuModuleUnload(mod), "u")
            n_ok = sum(1 for r in e_res if r["found_planted"])
            print(f"  VERIFY {vc['name']:22s}: {n_ok}/{len(e_res)} entries found planted key", flush=True)
            rep["verify"].append({"name": vc["name"], "entries": e_res})

        for bc in man["bench"]:
            bufs = [C.create_string_buffer((a.bundle / f).read_bytes()) for f in bc["cubins"]]
            mod, fns = load_funcs(bufs[0], bc["funcs"], funcload)
            per_blk = []
            best = None
            for blk in bc["blocks"]:
                r = bench_compute(fns, bc["gws_threads"], bc["keys_per_slab"], blk,
                                  stream, d_cnt, d_hits, max_hits, sustain_s=5.0)
                per_blk.append(r)
                if best is None or r["sust_gdes"] > best["sust_gdes"]:
                    best = r
            ck(cu.cuModuleUnload(mod), "ub")

            reps = 15 if (bc["keys_per_slab"] * bc["n_entries"]) >= (1 << 28) else 25
            to = bench_turnover(bufs, bc["funcs"], bc["gws_threads"], bc["keys_per_slab"],
                                best["block"], stream, d_cnt, d_hits, max_hits, reps, funcload)
            days_e2e = (1 << 56) / (max(to["serial_gdes"], to["pipelined_gdes"]) * 1e9 * 86400.0)
            print(f"  BENCH  {bc['name']:22s} | best blk={best['block']:3d} "
                  f"comp={best['sust_gdes']:6.2f} GDES/s | "
                  f"serial={to['serial_gdes']:6.2f} pipe={to['pipelined_gdes']:6.2f} GDES/s "
                  f"({days_e2e:.2f}d) phases={[round(x,2) for x in to['serial_phase_ms']]}",
                  flush=True)
            rep["bench"].append({
                "name": bc["name"], "L": bc["L"], "n_entries": bc["n_entries"],
                "eff_hot": bc["eff_hot"], "gcounts": bc["gcounts"],
                "per_block": per_blk, "best_block": best["block"],
                "best_sust_gdes": best["sust_gdes"], "turnover": to,
            })
    finally:
        ck(cu.cuMemFree_v2(d_cnt), "fc")
        ck(cu.cuMemFree_v2(d_hits), "fh")
        ck(cu.cuCtxDestroy_v2(ctx), "d")

    a.out.write_text(json.dumps(rep, indent=1))
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
