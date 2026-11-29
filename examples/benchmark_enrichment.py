#!/usr/bin/env python3
"""Reproducible DUD-E / LIT-PCBA Enrichment Benchmark Runner for PandaROCS.

Usage:
    python examples/benchmark_enrichment.py \
        --query crystal_ligand.sdf \
        --actives actives_3d.sdf.gz \
        --decoys decoys_3d.sdf.gz \
        --receptor receptor.pdb \
        --pandarocs ./target/release/pandarocs
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run DUD-E / LIT-PCBA enrichment benchmark with PandaROCS")
    parser.add_argument("--query", required=True, help="Reference 3D ligand (.sdf/.mol2)")
    parser.add_argument("--actives", required=True, help="Actives 3D conformers (.sdf/.sdf.gz/.mol2)")
    parser.add_argument("--decoys", required=True, help="Decoys 3D conformers (.sdf/.sdf.gz/.mol2)")
    parser.add_argument("--receptor", default=None, help="Optional receptor pocket (.pdb/.cif)")
    parser.add_argument("--pandarocs", default="pandarocs", help="Path to pandarocs binary")
    parser.add_argument("--opt-mode", default="combo", choices=["combo", "shape"])
    parser.add_argument("--starts", type=int, default=4, choices=[4, 10])
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="pandarocs_eval_") as tmp:
        tmp_path = Path(tmp)
        db_path = tmp_path / "benchmark.prodb"
        hits_path = tmp_path / "hits.tsv"
        actives_ids = tmp_path / "actives.txt"

        # Extract active titles (first line of each SDF record) for exact active matching
        import gzip

        opener = gzip.open if args.actives.endswith(".gz") else open
        names = set()
        with opener(args.actives, "rt", encoding="utf-8", errors="ignore") as fh:
            expect_title = True
            for line in fh:
                if expect_title:
                    title = line.strip()
                    if title:
                        names.add(title.split("_conf")[0].split("#")[0])
                    expect_title = False
                elif line.strip() == "$$$$":
                    expect_title = True
        actives_ids.write_text("\n".join(sorted(names)) + "\n")

        subprocess.run(
            [args.pandarocs, "index", "-i", args.actives, args.decoys, "-o", str(db_path)],
            check=True,
        )

        screen_cmd = [
            args.pandarocs,
            "screen",
            "-q",
            args.query,
            "-d",
            str(db_path),
            "-o",
            str(hits_path),
            "--top",
            "1000000",
            "--opt-mode",
            args.opt_mode,
            "--starts",
            str(args.starts),
        ]
        if args.receptor:
            screen_cmd.extend(["--receptor", args.receptor])
        subprocess.run(screen_cmd, check=True)

        eval_out = subprocess.check_output(
            [args.pandarocs, "eval", "--hits", str(hits_path), "--actives", str(actives_ids), "--json"],
            text=True,
        )
        metrics = json.loads(eval_out)
        print("\n=== PandaROCS Virtual Screening Enrichment Summary ===")
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
