# Copyright (c) 2026 hackingotter
# SPDX-License-Identifier: MIT

"""Verify every circuit in the shipped `circuits/` collection."""

from __future__ import annotations

import json
from pathlib import Path

from desboxes.circuit import Circuit

ROOT = Path(__file__).resolve().parent.parent
CIRCUITS_DIR = ROOT / "circuits"


def test_circuit_collection_manifest_and_verification():
    manifest_path = CIRCUITS_DIR / "manifest.json"
    assert manifest_path.is_file(), "circuits/manifest.json missing"
    manifest = json.loads(manifest_path.read_text())

    total = 0
    for s in range(1, 9):
        entry = manifest["sboxes"][f"S{s}"]
        jsonl_path = CIRCUITS_DIR / entry["file"]
        assert jsonl_path.is_file(), f"missing {jsonl_path}"

        lines = [line for line in jsonl_path.read_text().splitlines() if line.strip()]
        assert len(lines) == entry["count"]
        total += len(lines)

        seen_ids = set()
        seen_shas = set()
        for line in lines:
            rec = json.loads(line)
            assert rec["sbox"] == s
            assert rec["id"] not in seen_ids
            seen_ids.add(rec["id"])
            assert rec["sha256"] not in seen_shas
            seen_shas.add(rec["sha256"])

            c = Circuit.from_dict(rec)
            assert c.verify(s - 1), f"{rec['id']} failed S{s} truth-table verification"
            assert len(c.nodes) == rec["luts"], f"{rec['id']} is not compacted"
            assert c.lut_count() == rec["luts"]
            assert c.acc_count() == rec["acc_ops"]
            assert c.key_count() == rec["key_ops"]
            assert c.peak_live() == rec["peak_live"]
            assert c.depth() == rec["depth"]
            assert sum(c.fusable_outputs()) == rec["fusable_outputs"]
            assert len(c.absorbed_inputs()) == rec["absorbed_inputs"]

    assert total == manifest["total_circuits"]
    assert total >= 1000
