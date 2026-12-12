# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""desboxes: tooling to search for and verify bitsliced DES S-box circuits
optimized for 3-input ternary LUT instructions (NVIDIA LOP3.LUT, AVX-512
VPTERNLOG, AMD V_BITOP3_B32).

Modules:
  sboxes  -- the 8 standard DES S-box tables and target truth-table columns.
  circuit -- straight-line LOP3 circuit representation, bitslice simulator,
             exhaustive correctness check, and the Turing cost model
             (LUT count -> peak live registers -> dependency depth).
"""

from .sboxes import SBOXES, sbox_lookup, target_columns, INPUT_VAR_MASKS
from .circuit import Circuit, Node, LOP3

__all__ = [
    "SBOXES",
    "sbox_lookup",
    "target_columns",
    "INPUT_VAR_MASKS",
    "Circuit",
    "Node",
    "LOP3",
]
