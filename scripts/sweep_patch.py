# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""SASS immediate-patcher for the specialized DES counter-sweep kernel.

A specialized sweep cubin (scripts/sweep_kernel.sweep_source compiled by nvcc,
one per key-prefix "slab") fixes the top 51-L key bits as compile-time
constants, which fold into the LOP3 LUT immediates.  For a fixed depth L and a
fixed S-box set the *topology* of the re-eliminated netlist is identical across
every slab -- only the 8-bit LOP3 immediates change (verified in
scripts/specialize.py's constant propagation and on the cubins themselves:
every byte that differs between two slabs sits at byte 9 of a 16-byte
LOP3.LUT instruction).  So one nvcc-built "template" cubin per depth reproduces
every other slab's cubin *byte-for-byte* by poking one immediate byte per
varying gate -- no per-slab compile.

This module builds such a template (a one-time calibration that compiles a
handful of real slabs) and then patches it for any slab base in microseconds.

Each final gate's immediate depends on at most 3 of the constant key bits, so a
tiny per-gate lookup table turns the per-slab immediate vector (otherwise a
~320 ms re-synthesis) into a few-microsecond array fill.

CLI:
  python scripts/sweep_patch.py template --depth 16 --out build/tpl_L16 \
      [--assembled results/cgp_s5s3/assembled.json] [--wgs 64]
  python scripts/sweep_patch.py patch --template build/tpl_L16 \
      --base 0x1234... --out slab.cubin
  python scripts/sweep_patch.py verify-bytes --template build/tpl_L16 --n 8
  python scripts/sweep_patch.py gpu-manifest --template build/tpl_L16 \
      --bases 0x..,0x.. --out build/gpuverify
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import struct
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from desboxes import desnet, lutmap  # noqa: E402
from desboxes.circuit import Circuit  # noqa: E402
from cuda_env import ARCH, IMAGE, MISC_H  # noqa: E402
from sweep_kernel import sweep_source  # noqa: E402
from specialize import specialize  # noqa: E402

DEFAULT_ASSEMBLED = "results/cgp_s5s3/assembled.json"
IMM_BYTE = 9           # byte offset of the LUT immediate within a 16-byte LOP3
INSTR_BYTES = 16


# --------------------------------------------------------------------------
# netlist / immediate vectors
# --------------------------------------------------------------------------
def load_net(assembled: str):
    data = json.loads((ROOT / assembled).read_text())
    boxes = [Circuit.from_dict(c) for c in data["circuits"]]
    return desnet.build(boxes, 0), data


def _const(L: int, base: int) -> dict:
    kl = range(desnet.NB, desnet.NB + desnet.NK)
    first = desnet.NB  # key leaf id for key bit 0
    return {first + q: (base >> q) & 1 for q in range(5 + L, 56)}


def spec_netlist(net, L: int, base: int):
    s = specialize(net, _const(L, base))
    return lutmap.eliminate(lutmap.mapped_netlist(s, lutmap.map_netlist(s)))


def imm_vector(net, L: int, base: int) -> list:
    """Ground-truth gate-order immediate vector for a slab (slow: ~320 ms)."""
    return [g[3] for g in spec_netlist(net, L, base).gates]


# worker globals for multiprocessing
_W = {}


def _worker_init(assembled, L):
    _W["net"], _ = load_net(assembled)
    _W["L"] = L


def _worker_imm(base):
    return imm_vector(_W["net"], _W["L"], base)


# --------------------------------------------------------------------------
# fast per-slab immediate tables (each gate depends on <= a few const bits)
# --------------------------------------------------------------------------
class SlabImmediates:
    """base -> immediate vector, via one small LUT per gate."""

    def __init__(self, L, const_bits, ref, deps, tables):
        self.L = L
        self.const_bits = const_bits       # list of key-bit indices (5+L..55)
        self.ref = ref                     # imm vector at base 0 (full)
        self.deps = deps                   # per gate: sorted tuple of dep bits
        self.tables = tables               # per gate: {key_tuple: imm}

    def imms(self, base: int) -> list:
        out = self.ref[:]
        for gi, bits in self.deps:
            key = tuple((base >> q) & 1 for q in bits)
            out[gi] = self.tables[gi][key]
        return out

    def to_dict(self):
        return {
            "L": self.L,
            "const_bits": self.const_bits,
            "ref": self.ref,
            "deps": [[gi, list(bits)] for gi, bits in self.deps],
            "tables": {str(gi): {",".join(map(str, k)): v for k, v in t.items()}
                       for gi, t in self.tables.items()},
        }

    @classmethod
    def from_dict(cls, d):
        deps = [(gi, tuple(bits)) for gi, bits in d["deps"]]
        tables = {}
        for gis, t in d["tables"].items():
            gi = int(gis)
            tables[gi] = {tuple(int(x) for x in k.split(",") if x != ""): v
                          for k, v in t.items()}
        return cls(d["L"], d["const_bits"], d["ref"], deps, tables)

    @classmethod
    def build(cls, assembled, L, n_probe=12, n_verify=256, seed=0, workers=None):
        """Discover each gate's constant-bit dependence and tabulate it."""
        net, _ = load_net(assembled)
        const_bits = list(range(5 + L, 56))
        rng = random.Random(seed)
        # probe bases: 0, all-ones, and random; for each flip every const bit
        probe_bases = [0, (1 << 56) - 1] + [rng.getrandbits(56) for _ in range(n_probe)]
        jobs = []
        for b in probe_bases:
            jobs.append(b)
            for q in const_bits:
                jobs.append(b ^ (1 << q))
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=workers,
                                 initializer=_worker_init,
                                 initargs=(assembled, L)) as ex:
            vecs = dict(zip(jobs, ex.map(_worker_imm, jobs, chunksize=4)))
        ref0 = vecs[0]
        ng = len(ref0)
        dep_bits = [set() for _ in range(ng)]
        for b in probe_bases:
            base_vec = vecs[b]
            for q in const_bits:
                fv = vecs[b ^ (1 << q)]
                for gi in range(ng):
                    if fv[gi] != base_vec[gi]:
                        dep_bits[gi].add(q)
        deps = [(gi, tuple(sorted(dep_bits[gi]))) for gi in range(ng) if dep_bits[gi]]
        # tabulate: fill every gate's table over its <=k dep bits
        obj = cls(L, const_bits, ref0, deps, {gi: {} for gi, _ in deps})
        obj._fill_tables(assembled, L, workers)
        # verify fast path reproduces ground truth on fresh random bases
        obj._verify(assembled, L, n_verify, rng, workers)
        print(f"  SlabImmediates L{L}: {ng} gates, {len(deps)} varying, "
              f"max deps {max((len(b) for _, b in deps), default=0)}, "
              f"built in {time.perf_counter()-t0:.1f}s", flush=True)
        return obj

    def _fill_tables(self, assembled, L, workers, n_random=128):
        # Fill each gate's table over its <=3 dep bits. A pool of random bases
        # covers almost every gate's 2^|dep| combos; any gap is then filled with
        # a base synthesized to hit exactly the missing combo.
        rng = random.Random(99)
        bases = [rng.getrandbits(56) for _ in range(n_random)]
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init,
                                 initargs=(assembled, L)) as ex:
            vecs = list(ex.map(_worker_imm, bases, chunksize=4))
        for vec, base in zip(vecs, bases):
            for gi, bits in self.deps:
                self.tables[gi][tuple((base >> q) & 1 for q in bits)] = vec[gi]
        extra = []
        for gi, bits in self.deps:
            for combo in range(1 << len(bits)):
                key = tuple((combo >> i) & 1 for i in range(len(bits)))
                if key not in self.tables[gi]:
                    extra.append(sum((key[i] << q) for i, q in enumerate(bits)))
        extra = list(dict.fromkeys(extra))
        if extra:
            with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init,
                                     initargs=(assembled, L)) as ex:
                evecs = list(ex.map(_worker_imm, extra, chunksize=4))
            for vec, base in zip(evecs, extra):
                for gi, bits in self.deps:
                    self.tables[gi].setdefault(tuple((base >> q) & 1 for q in bits), vec[gi])

    def _verify(self, assembled, L, n, rng, workers):
        net, _ = load_net(assembled)
        bases = [rng.getrandbits(56) for _ in range(n)]
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init,
                                 initargs=(assembled, L)) as ex:
            truth = list(ex.map(_worker_imm, bases, chunksize=4))
        for base, t in zip(bases, truth):
            if self.imms(base) != t:
                raise RuntimeError(f"fast immediate table wrong at base {base:#x}")


# --------------------------------------------------------------------------
# ELF / cubin helpers
# --------------------------------------------------------------------------
def elf_sections(elf: bytes):
    e_shoff = struct.unpack_from("<Q", elf, 0x28)[0]
    e_shentsize = struct.unpack_from("<H", elf, 0x3a)[0]
    e_shnum = struct.unpack_from("<H", elf, 0x3c)[0]
    e_shstrndx = struct.unpack_from("<H", elf, 0x3e)[0]
    raw = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        name, typ, flags, addr, offset, size = struct.unpack_from("<IIQQQQ", elf, off)
        raw.append((name, offset, size))
    stroff = raw[e_shstrndx][1]

    def nm(n):
        end = elf.index(b"\0", stroff + n)
        return elf[stroff + n:end].decode()
    return [(nm(n), o, s) for n, o, s in raw]


def text_section(elf: bytes, func: str):
    for name, off, size in elf_sections(elf):
        if name == f".text.{func}":
            return off, size
    raise RuntimeError(f".text.{func} not found")


# --------------------------------------------------------------------------
# docker compile of sweep slabs
# --------------------------------------------------------------------------
def compile_slabs(net, L, bases, wgs, workdir: Path):
    """Compile one sweep cubin per base; return {base: cubin bytes}."""
    workdir.mkdir(parents=True, exist_ok=True)
    cmds, tags = [], {}
    for base in bases:
        sp = spec_netlist(net, L, base)
        tag = f"s_{L}_{base:014x}"
        tags[base] = tag
        d = workdir / "src" / tag
        d.mkdir(parents=True, exist_ok=True)
        (d / "k.cu").write_text(MISC_H + sweep_source(sp, "des_ours_sweep"))
        cmds.append(f"(cd /work/src/{tag} && nvcc -arch={ARCH} -cubin -O3 -I. "
                    f"-DWORK_GROUP_SIZE={wgs} -DSWEEP_LOG={L} -DBASE={base}ULL "
                    f"-o ../../{tag}.cubin k.cu > ptxas.txt 2>&1) &")
    subprocess.run(["docker", "run", "--rm", "-v", f"{workdir}:/work", IMAGE, "sh", "-c",
                    "\n".join(cmds) + "\nwait"], check=True)
    out = {}
    for base, tag in tags.items():
        cb = workdir / f"{tag}.cubin"
        if not cb.exists():
            raise RuntimeError(f"{tag}: compile failed\n"
                               f"{(workdir / 'src' / tag / 'ptxas.txt').read_text()[-2000:]}")
        out[base] = cb.read_bytes()
    return out


# --------------------------------------------------------------------------
# Template
# --------------------------------------------------------------------------
class Template:
    def __init__(self, cubin, func, L, wgs, toff, sites, slabimm, assembled, set_hash):
        self.cubin = cubin          # template (base-0) cubin bytes
        self.func = func
        self.L = L
        self.wgs = wgs
        self.toff = toff            # .text.<func> file offset
        self.sites = sites          # list of (file_byte_offset, gate_index)
        self.slabimm = slabimm      # SlabImmediates
        self.assembled = assembled
        self.set_hash = set_hash

    def patch(self, base: int) -> bytes:
        imms = self.slabimm.imms(base)
        buf = bytearray(self.cubin)
        for off, gi in self.sites:
            buf[off] = imms[gi]
        return bytes(buf)

    def fresh_buffer(self) -> bytearray:
        """A reusable patch target pre-loaded with the template bytes."""
        return bytearray(self.cubin)

    def patch_into(self, buf: bytearray, base: int) -> bytearray:
        """Patch a slab in place into `buf` (reuse one buffer across a sweep,
        avoiding a per-slab copy of the whole cubin). Returns `buf`."""
        imms = self.slabimm.imms(base)
        for off, gi in self.sites:
            buf[off] = imms[gi]
        return buf

    def save(self, outdir: Path):
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "template.cubin").write_bytes(self.cubin)
        meta = {
            "func": self.func, "L": self.L, "wgs": self.wgs, "toff": self.toff,
            "sites": self.sites, "assembled": self.assembled, "set_hash": self.set_hash,
            "slabimm": self.slabimm.to_dict(),
            "base0": 0,
        }
        (outdir / "template.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, outdir: Path):
        meta = json.loads((outdir / "template.json").read_text())
        cubin = (outdir / "template.cubin").read_bytes()
        return cls(cubin, meta["func"], meta["L"], meta["wgs"], meta["toff"],
                   [tuple(s) for s in meta["sites"]],
                   SlabImmediates.from_dict(meta["slabimm"]),
                   meta["assembled"], meta["set_hash"])


def build_template(assembled, L, wgs, n_calib, workdir: Path, workers=None):
    net, data = load_net(assembled)
    set_hash = hashlib.sha256(
        json.dumps(data["circuits"], sort_keys=True).encode()).hexdigest()[:16]
    func = "des_ours_sweep"
    print(f"building template L{L} wgs{wgs} ({func})", flush=True)

    slabimm = SlabImmediates.build(assembled, L, workers=workers)

    # calibration slabs (random) + the template base (0)
    rng = random.Random(12345)
    calib_bases = [rng.getrandbits(56) for _ in range(n_calib)]
    all_bases = [0] + calib_bases
    print(f"  compiling {len(all_bases)} calibration slabs ...", flush=True)
    cubins = compile_slabs(net, L, all_bases, wgs, workdir)
    template = cubins[0]
    toff, tsize = text_section(template, func)
    nslots = tsize // INSTR_BYTES

    # find instruction slots whose immediate byte varies across calibration
    varying_slots = []
    for slot in range(nslots):
        off = toff + slot * INSTR_BYTES + IMM_BYTE
        vals = {cubins[b][off] for b in all_bases}
        if len(vals) > 1:
            varying_slots.append(off)
    # confirm all other inter-slab diffs are exactly these bytes
    for b in calib_bases:
        diff = [i for i in range(len(template)) if template[i] != cubins[b][i]]
        bad = [i for i in diff if i not in set(varying_slots)]
        if bad:
            raise RuntimeError(f"slab {b:#x}: {len(bad)} diffs outside known imm sites, "
                               f"e.g. {bad[:8]}")

    # signature-match each varying slot to the gate carrying its immediate
    gate_sig = {}
    imm_by_base = {b: slabimm.imms(b) for b in all_bases}
    ng = len(imm_by_base[0])
    for gi in range(ng):
        sig = tuple(imm_by_base[b][gi] for b in all_bases)
        gate_sig.setdefault(sig, []).append(gi)
    sites = []
    unresolved = 0
    for off in varying_slots:
        sig = tuple(cubins[b][off] for b in all_bases)
        cands = gate_sig.get(sig)
        if not cands:
            unresolved += 1
            continue
        sites.append((off, cands[0]))
    if unresolved:
        raise RuntimeError(f"{unresolved} varying slots had no matching gate signature "
                           f"(increase --n-calib)")
    tpl = Template(template, func, L, wgs, toff, sites, slabimm, assembled, set_hash)

    # self-check: reconstruct every calibration cubin byte-for-byte
    for b in all_bases:
        if tpl.patch(b) != cubins[b]:
            raise RuntimeError(f"template reconstruction mismatch at base {b:#x}")
    print(f"  template OK: {len(sites)} patch sites, "
          f"reconstructs all {len(all_bases)} calibration slabs byte-for-byte", flush=True)
    return tpl, net


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def cmd_template(a):
    work = ROOT / a.out / "_build"
    tpl, _ = build_template(a.assembled, a.depth, a.wgs, a.n_calib, work, a.workers)
    tpl.save(ROOT / a.out)
    print(f"saved template -> {a.out}")


def cmd_patch(a):
    tpl = Template.load(ROOT / a.template)
    base = int(a.base, 0)
    (ROOT / a.out).write_bytes(tpl.patch(base))
    print(f"patched slab base {base:#016x} -> {a.out}")


def cmd_verify_bytes(a):
    tpl = Template.load(ROOT / a.template)
    net, _ = load_net(tpl.assembled)
    rng = random.Random(777)
    bases = [rng.getrandbits(56) for _ in range(a.n)]
    work = ROOT / a.template / "_verify"
    cubins = compile_slabs(net, tpl.L, bases, tpl.wgs, work)
    ok = 0
    for b in bases:
        patched = tpl.patch(b)
        fresh = cubins[b]
        if patched == fresh:
            ok += 1
        else:
            diff = [i for i in range(len(fresh)) if patched[i] != fresh[i]]
            print(f"  base {b:#016x}: MISMATCH {len(diff)} bytes, e.g. {diff[:8]}")
    print(f"verify-bytes: {ok}/{a.n} held-out slabs reproduced byte-for-byte")
    import shutil
    shutil.rmtree(work, ignore_errors=True)
    if ok != a.n:
        sys.exit(1)


def cmd_gpu_manifest(a):
    """Emit a dir of fresh+patched cubins for a few bases + manifest for the GPU."""
    tpl = Template.load(ROOT / a.template)
    net, _ = load_net(tpl.assembled)
    bases = [int(x, 0) for x in a.bases.split(",")]
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    fresh = compile_slabs(net, tpl.L, bases, tpl.wgs, out / "_fresh")
    manifest = []
    for b in bases:
        pname = f"patched_{tpl.L}_{b:014x}.cubin"
        fname = f"fresh_{tpl.L}_{b:014x}.cubin"
        (out / pname).write_bytes(tpl.patch(b))
        (out / fname).write_bytes(fresh[b])
        manifest.append({"base": b, "L": tpl.L, "wgs": tpl.wgs, "func": tpl.func,
                         "patched": pname, "fresh": fname})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    import shutil
    shutil.rmtree(out / "_fresh", ignore_errors=True)
    print(f"wrote {len(bases)} fresh+patched pairs + manifest -> {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("template")
    t.add_argument("--depth", type=int, required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--assembled", default=DEFAULT_ASSEMBLED)
    t.add_argument("--wgs", type=int, default=64)
    t.add_argument("--n-calib", type=int, default=24)
    t.add_argument("--workers", type=int, default=None)
    t.set_defaults(fn=cmd_template)

    p = sub.add_parser("patch")
    p.add_argument("--template", required=True)
    p.add_argument("--base", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_patch)

    v = sub.add_parser("verify-bytes")
    v.add_argument("--template", required=True)
    v.add_argument("--n", type=int, default=8)
    v.set_defaults(fn=cmd_verify_bytes)

    g = sub.add_parser("gpu-manifest")
    g.add_argument("--template", required=True)
    g.add_argument("--bases", required=True, help="comma-separated 0x bases")
    g.add_argument("--out", required=True)
    g.set_defaults(fn=cmd_gpu_manifest)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
