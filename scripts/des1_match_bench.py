# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""GPU verifier & benchmark for the in-register-match DES1 prototype.

Stdlib-only ctypes CUDA-driver runner (runs on the Windows RTX 2080 Super host).
Verifies planted-key recovery (patched vs fresh cubins and runtime-offset baseline)
and benchmarks compute-only + end-to-end module-turnover GDES/s.

  python des1_match_bench.py <bundle_dir> <out.json>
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


def run_once(fn, gws, block, stream, d_cnt, d_hits, max_hits, rt_args=None):
    zero = C.c_uint32(0)
    ck(cu.cuMemcpyHtoDAsync_v2(d_cnt, C.byref(zero), C.c_size_t(4), stream), "zero cnt")
    max_h = C.c_uint32(max_hits)
    if rt_args is None:
        params = (C.c_void_p * 3)(
            C.addressof(d_cnt), C.addressof(d_hits), C.addressof(max_h))
    else:
        base_u64 = C.c_uint64(rt_args[0])
        tgt_u32 = C.c_uint32(rt_args[1])
        params = (C.c_void_p * 5)(
            C.addressof(d_cnt), C.addressof(d_hits), C.addressof(max_h),
            C.addressof(base_u64), C.addressof(tgt_u32))
    ck(cu.cuLaunchKernel(fn, gws // block, 1, 1, block, 1, 1, 0, stream, params, None), "launch")
    ck(cu.cuStreamSynchronize(stream), "sync")
    cnt = C.c_uint32()
    ck(cu.cuMemcpyDtoH_v2(C.byref(cnt), d_cnt, C.c_size_t(4)), "read cnt")
    n = min(cnt.value, max_hits)
    hits = []
    if n:
        buf = (C.c_uint32 * (2 * n))()
        ck(cu.cuMemcpyDtoH_v2(buf, d_hits, C.c_size_t(8 * n)), "read hits")
        for i in range(n):
            sec, mask = int(buf[2 * i]), int(buf[2 * i + 1])
            for lane in range(32):
                if (mask >> lane) & 1:
                    hits.append([sec, lane])
    hits.sort()
    return int(cnt.value), hits


def load_fn(img_buf, func_name, funcload):
    mod = C.c_void_p()
    ck(cu.cuModuleLoadData(C.byref(mod), img_buf), "load")
    fn = C.c_void_p()
    ck(cu.cuModuleGetFunction(C.byref(fn), mod, func_name.encode()), "getfn")
    if funcload:
        ck(funcload(fn), "funcload")
    return mod, fn


def bench_compute(fn, gws, block, stream, d_cnt, d_hits, max_hits, reps, rt_args=None, sustain_s=5.0):
    zero = C.c_uint32(0)
    max_h = C.c_uint32(max_hits)
    if rt_args is None:
        params = (C.c_void_p * 3)(
            C.addressof(d_cnt), C.addressof(d_hits), C.addressof(max_h))
    else:
        base_u64 = C.c_uint64(rt_args[0])
        tgt_u32 = C.c_uint32(rt_args[1])
        params = (C.c_void_p * 5)(
            C.addressof(d_cnt), C.addressof(d_hits), C.addressof(max_h),
            C.addressof(base_u64), C.addressof(tgt_u32))

    # Warmup
    for _ in range(3):
        ck(cu.cuMemcpyHtoDAsync_v2(d_cnt, C.byref(zero), C.c_size_t(4), stream), "z")
        ck(cu.cuLaunchKernel(fn, gws // block, 1, 1, block, 1, 1, 0, stream, params, None), "w")
    ck(cu.cuStreamSynchronize(stream), "wsync")

    # Individual rounds
    times = []
    for _ in range(reps):
        ck(cu.cuMemcpyHtoDAsync_v2(d_cnt, C.byref(zero), C.c_size_t(4), stream), "z")
        ck(cu.cuStreamSynchronize(stream), "sync0")
        t0 = time.perf_counter()
        ck(cu.cuLaunchKernel(fn, gws // block, 1, 1, block, 1, 1, 0, stream, params, None), "l")
        ck(cu.cuStreamSynchronize(stream), "sync")
        times.append(time.perf_counter() - t0)

    # Sustained window (back-to-back launches)
    ck(cu.cuMemcpyHtoDAsync_v2(d_cnt, C.byref(zero), C.c_size_t(4), stream), "z")
    ck(cu.cuStreamSynchronize(stream), "syncs")
    t_start = time.perf_counter()
    n_sust = 0
    while True:
        ck(cu.cuLaunchKernel(fn, gws // block, 1, 1, block, 1, 1, 0, stream, params, None), "ls")
        n_sust += 1
        if n_sust % (4 if gws >= (1 << 23) else 32) == 0:
            ck(cu.cuStreamSynchronize(stream), "syncs")
            if time.perf_counter() - t_start >= sustain_s:
                break
    ck(cu.cuStreamSynchronize(stream), "syncs_end")
    t_sust = time.perf_counter() - t_start

    keys = gws * 32
    med_s = median(times)
    peak_gdes = keys / min(times) / 1e9
    med_gdes = keys / med_s / 1e9
    sust_gdes = (keys * n_sust) / t_sust / 1e9
    return {
        "gws": gws, "block": block, "med_ms": med_s * 1e3,
        "peak_gdes": peak_gdes, "med_gdes": med_gdes, "sust_gdes": sust_gdes,
        "n_sust": n_sust, "t_sust": t_sust,
    }


def bench_turnover(img_bufs, func_name, gws, block, stream, d_cnt, d_hits, max_hits, reps, funcload):
    zero = C.c_uint32(0)
    max_h = C.c_uint32(max_hits)
    params = (C.c_void_p * 3)(C.addressof(d_cnt), C.addressof(d_hits), C.addressof(max_h))

    # Serial: load -> getfn -> launch+sync -> unload
    serial_rows = []
    for i in range(reps + 3):
        buf = img_bufs[i % len(img_bufs)]
        t0 = time.perf_counter()
        mod = C.c_void_p()
        ck(cu.cuModuleLoadData(C.byref(mod), buf), "load")
        t1 = time.perf_counter()
        fn = C.c_void_p()
        ck(cu.cuModuleGetFunction(C.byref(fn), mod, func_name.encode()), "getfn")
        if funcload:
            ck(funcload(fn), "fl")
        t2 = time.perf_counter()
        ck(cu.cuMemcpyHtoDAsync_v2(d_cnt, C.byref(zero), C.c_size_t(4), stream), "z")
        ck(cu.cuLaunchKernel(fn, gws // block, 1, 1, block, 1, 1, 0, stream, params, None), "l")
        ck(cu.cuStreamSynchronize(stream), "sync")
        t3 = time.perf_counter()
        ck(cu.cuModuleUnload(mod), "unload")
        t4 = time.perf_counter()
        if i >= 3:
            serial_rows.append([t1 - t0, t2 - t1, t3 - t2, t4 - t3])

    med_ph = [median(r[k] for r in serial_rows) for k in range(4)]
    serial_tot = sum(med_ph)
    keys = gws * 32

    # Pipelined / double-buffered: while slab i runs on GPU, load slab i+1 on CPU
    # and unload slab i-1 after sync!
    mod_cur, fn_cur = load_fn(img_bufs[0], func_name, funcload)
    ck(cu.cuMemcpyHtoDAsync_v2(d_cnt, C.byref(zero), C.c_size_t(4), stream), "z")
    ck(cu.cuLaunchKernel(fn_cur, gws // block, 1, 1, block, 1, 1, 0, stream, params, None), "l0")
    ck(cu.cuStreamSynchronize(stream), "s0")

    t_pipe0 = time.perf_counter()
    for i in range(reps):
        ck(cu.cuMemcpyHtoDAsync_v2(d_cnt, C.byref(zero), C.c_size_t(4), stream), "z")
        ck(cu.cuLaunchKernel(fn_cur, gws // block, 1, 1, block, 1, 1, 0, stream, params, None), "lp")
        # Overlap next module load with GPU execution of current slab!
        mod_nxt, fn_nxt = load_fn(img_bufs[(i + 1) % len(img_bufs)], func_name, funcload)
        ck(cu.cuStreamSynchronize(stream), "sp")
        ck(cu.cuModuleUnload(mod_cur), "up")
        mod_cur, fn_cur = mod_nxt, fn_nxt
    t_pipe = time.perf_counter() - t_pipe0
    ck(cu.cuModuleUnload(mod_cur), "up_end")

    return {
        "serial_phase_ms": [x * 1e3 for x in med_ph],
        "serial_gdes": keys / serial_tot / 1e9,
        "pipelined_gdes": (keys * reps) / t_pipe / 1e9,
        "pipelined_ms_per_slab": (t_pipe / reps) * 1e3,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bundle", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()

    manifest = json.loads((a.bundle / "manifest.json").read_text())
    ctx, stream, dev_name = setup()
    funcload = getattr(cu, "cuFuncLoad", None)
    max_hits = 4096
    d_cnt, d_hits = C.c_uint64(), C.c_uint64()
    ck(cu.cuMemAlloc_v2(C.byref(d_cnt), C.c_size_t(4)), "alloc cnt")
    ck(cu.cuMemAlloc_v2(C.byref(d_hits), C.c_size_t(8 * max_hits)), "alloc hits")

    report = {"device": dev_name, "verify": [], "bench": []}
    try:
        print(f"Device: {dev_name}", flush=True)
        # 1. Verify planted keys on every test case
        for tc in manifest["verify"]:
            L = tc["L"]
            gws = 1 << L
            pbuf = C.create_string_buffer((a.bundle / tc["patched"]).read_bytes())
            pmod, pfn = load_fn(pbuf, tc["func"], funcload)
            pcnt, phits = run_once(pfn, gws, 128, stream, d_cnt, d_hits, max_hits)
            ck(cu.cuModuleUnload(pmod), "unload p")

            planted = [tc["planted_section"], tc["planted_lane"]]
            found = planted in phits
            fresh_match = None
            if tc.get("fresh"):
                fbuf = C.create_string_buffer((a.bundle / tc["fresh"]).read_bytes())
                fmod, ffn = load_fn(fbuf, tc["func"], funcload)
                fcnt, fhits = run_once(ffn, gws, 128, stream, d_cnt, d_hits, max_hits)
                ck(cu.cuModuleUnload(fmod), "unload f")
                fresh_match = (phits == fhits)

            rt_match = None
            if tc.get("rt"):
                rbuf = C.create_string_buffer((a.bundle / tc["rt"]).read_bytes())
                rmod, rfn = load_fn(rbuf, "des1_match_rt", funcload)
                rcnt, rhits = run_once(rfn, gws, 128, stream, d_cnt, d_hits, max_hits,
                                       rt_args=(tc["base"], tc["target_r15"]))
                ck(cu.cuModuleUnload(rmod), "unload r")
                rt_match = (phits == rhits)

            rec = {
                "name": tc["name"], "L": L, "base": tc["base"],
                "target_r15": tc["target_r15"], "planted": planted,
                "found_planted": found, "total_r15_hits": len(phits),
                "hits": phits, "fresh_match": fresh_match, "rt_match": rt_match,
            }
            report["verify"].append(rec)
            print(f"  VERIFY {tc['name']}: found_planted={found}, hits={len(phits)}, "
                  f"fresh_match={fresh_match}, rt_match={rt_match}", flush=True)

        # 2. Benchmark compute-only + turnover across block sizes
        for b in manifest["bench"]:
            L = b["L"]
            gws = 1 << L
            bufs = [C.create_string_buffer((a.bundle / f).read_bytes()) for f in b["cubins"]]
            mod, fn = load_fn(bufs[0], b["func"], funcload)
            rt_args = (b["base"], b["target_r15"]) if b.get("is_rt") else None
            best = None
            per_block = []
            for blk in b["blocks"]:
                r = bench_compute(fn, gws, blk, stream, d_cnt, d_hits, max_hits,
                                  reps=b["reps"], rt_args=rt_args, sustain_s=b.get("sustain_s", 5.0))
                per_block.append(r)
                if best is None or r["sust_gdes"] > best["sust_gdes"]:
                    best = r
                print(f"  BENCH {b['name']} blk={blk:3d}: med={r['med_gdes']:6.2f} "
                      f"sust={r['sust_gdes']:6.2f} GDES/s ({r['med_ms']:.3f} ms/slab)", flush=True)
            ck(cu.cuModuleUnload(mod), "unload b")

            turnover = None
            if not b.get("is_rt"):
                turnover = bench_turnover(bufs, b["func"], gws, best["block"], stream,
                                          d_cnt, d_hits, max_hits,
                                          reps=20 if L == 24 else 80, funcload=funcload)
                print(f"  TURNOVER {b['name']} blk={best['block']}: "
                      f"serial={turnover['serial_gdes']:.2f} GDES/s, "
                      f"pipelined={turnover['pipelined_gdes']:.2f} GDES/s "
                      f"(phases_ms={[round(x, 3) for x in turnover['serial_phase_ms']]})", flush=True)

            report["bench"].append({
                "name": b["name"], "L": L, "is_rt": bool(b.get("is_rt")),
                "per_block": per_block, "best_block": best["block"],
                "best_sust_gdes": best["sust_gdes"], "turnover": turnover,
            })
    finally:
        ck(cu.cuMemFree_v2(d_cnt), "free cnt")
        ck(cu.cuMemFree_v2(d_hits), "free hits")
        ck(cu.cuCtxDestroy_v2(ctx), "destroy")

    a.out.write_text(json.dumps(report, indent=1))
    print(f"wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
