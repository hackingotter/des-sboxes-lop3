# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""Host-side check of scripts/net_kernel.py kernels: run the emitted kernel
body (25 iterations + swaps, same text as the CUDA kernel) as plain C++ with
g++ in the container, and compare with the Python netlist reference.

  python scripts/net_host_check.py [--salt 0]
"""

from __future__ import annotations

import argparse
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from desboxes import desnet, lutmap  # noqa: E402
from net_kernel import VARIANTS, IMAGE, kernel_source, load_sets  # noqa: E402

HOST = r"""
#include <cstdio>
#include <cstdint>
typedef uint32_t vtype; typedef uint32_t DES_bs_vector; typedef uint32_t uint;
static inline uint lut3(uint a, uint b, uint c, unsigned imm) {
  uint r = 0;
  for (int m = 0; m < 8; m++) if (imm >> m & 1)
    r |= ((m & 4) ? a : ~a) & ((m & 2) ? b : ~b) & ((m & 1) ? c : ~c);
  return r;
}
#define __kernel static
#define __global
#define get_global_id(d) 0
#define get_global_size(d) 1
#define WORK_GROUP_SIZE 0
"""


def run_host(net, keys, name):
    src = kernel_source(net, name)
    # Start from the given B instead of zero so the check is non-trivial.
    src = src.replace("for (i = 0; i < 64; i++) B[i] = 0;",
                      "for (i = 0; i < 64; i++) B[i] = unchecked_hashes[i];")
    main = ("int main(){ uint k[56], h[64];"
            f" uint kk[56] = {{{','.join(map(str, keys[0]))}}};"
            f" uint bb[64] = {{{','.join(map(str, keys[1]))}}};"
            " for(int i=0;i<56;i++)k[i]=kk[i]; for(int i=0;i<64;i++)h[i]=bb[i];"
            f" {name}(k, h); for(int i=0;i<64;i++) printf(\"%u\\n\", h[i]); }}")
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        (Path(td) / "h.cpp").write_text(HOST + src + main)
        out = subprocess.run(["docker", "run", "--rm", "-v", f"{td}:/work", IMAGE, "sh", "-c",
                              "g++ -O1 -o h h.cpp && ./h"], check=True, capture_output=True, text=True)
    return [int(x) for x in out.stdout.split()]


def python_ref(net, salt, K, B0):
    mask = 0xFFFFFFFF
    B = list(B0)
    for _ in range(25):
        v = net.simulate(B + K, mask)
        new = [v[o] for o in net.outputs]
        B = [new[(i + 32) % 64] for i in range(64)]
    return [B[(i + 32) % 64] for i in range(64)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--salt", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(7)
    K = [rng.getrandbits(32) for _ in range(56)]
    B0 = [rng.getrandbits(32) for _ in range(64)]
    ok = True
    for name, cs in load_sets().items():
        net = desnet.build(cs, a.salt)
        mapped = lutmap.mapped_netlist(net, lutmap.map_netlist(net))
        want = python_ref(net, a.salt, K, B0)
        variants = [("plain", net)] + [(t, lutmap.eliminate(mapped, **kw)) for t, kw in VARIANTS]
        for tag, n in variants:
            got = run_host(n, (K, B0), f"k_{name}_{tag}")
            good = got == want
            ok &= good
            print(f"{name}-{tag}: {'match' if good else 'MISMATCH'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
