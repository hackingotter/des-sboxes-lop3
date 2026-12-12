# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""Shared CUDA build constants, LOP3 inline-PTX header, and SASS/ptxas parser."""

from __future__ import annotations

import re

IMAGE = "desboxes-cuda"
ARCH = "sm_75"

MISC_H = r"""
#pragma once
typedef unsigned int uint;
typedef unsigned char uchar;
typedef unsigned int vtype;
typedef unsigned int DES_bs_vector;
#define INLINE __device__ __forceinline__
#define __kernel extern "C" __global__
#define __global
#define __local __shared__
#define get_global_id(d) (blockIdx.x * blockDim.x + threadIdx.x)
#define get_global_size(d) (gridDim.x * blockDim.x)
#define get_local_id(d) (threadIdx.x)
#define barrier(f) __syncthreads()
#define HAVE_LUT3 1
#define lut3(a, b, c, imm) ({ uint r_; \
	asm ("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(r_) : "r"(a), "r"(b), "r"(c), "n"(imm)); r_; })
"""


def parse(ptxas: str, sass: str) -> dict:
    m = re.search(
        r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads"
        r".*?Used (\d+) registers",
        ptxas,
        re.S,
    )
    if not m:
        raise RuntimeError(ptxas)
    stack, st, ld, regs = map(int, m.groups())
    ins = re.findall(r"/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]*)", sass)
    ins = [i for i in ins if not i.startswith("NOP")]
    return {
        "regs": regs,
        "spill_st": st,
        "spill_ld": ld,
        "instrs": len(ins),
        "lop3": sum(i.startswith("LOP3") for i in ins),
        "ldl": sum(i.startswith("LDL") for i in ins),
        "stl": sum(i.startswith("STL") for i in ins),
        "lds": sum(i.startswith("LDS") for i in ins),
        "ldc": sum(i.startswith("LDC") or i.startswith("ULDC") for i in ins),
    }
