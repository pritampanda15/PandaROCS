#!/usr/bin/env python3
"""
Reproducible DUD-E Virtual Screening Benchmark Suite for PandaROCS.

Downloads official DUD-E crystal ligands, 3D actives, 3D property-matched decoys,
and receptor PDBs directly from https://dude.docking.org, indexes them into .prodb v2,
screens with PandaROCS (Shape-Only, Shape+Color Combo, and Combo + Receptor Exclusion),
evaluates exact ROC-AUC / BEDROC(20) / EF1% / EF5%, and optionally measures a head-to-head
throughput comparison against RDKit Open3DAlign (O3A).

Usage:
    python3 examples/benchmark_dude.py --targets pgh2 esr1 egfr aa2ar --rdkit-speed-n 500
"""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import time
import urllib.request
from pathlib import Path


DEFAULT_TARGETS = [
    ("pgh2", "COX-2 (Enzyme)"),
    ("esr1", "ESR1 (Nuclear Receptor)"),
    ("egfr", "EGFR (Kinase)"),
    ("aa2ar", "AA2AR (GPCR)"),
]


def download_if_missing(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "PandaROCS-Benchmark/0.2"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(dst, "wb") as out:
        out.write(resp.read())


def extract_mol2_names(mol2_gz: Path) -> set[str]:
    names: set[str] = set()
    with gzip.open(mol2_gz, "rt", errors="replace") as fh:
        expect_name = False
        for line in fh:
            if line.startswith("@<TRIPOS>MOLECULE"):
                expect_name = True
            elif expect_name:
                name = line.strip()
                if name:
                    names.add(name)
                expect_name = False
    return names


def run_cmd(cmd: list[str]) -> tuple[str, str, float]:
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return proc.stdout, proc.stderr, time.perf_counter() - t0


def benchmark_rdkit_speed(query_mol2: Path, actives_gz: Path, max_mols: int) -> dict | None:
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdMolAlign, rdShapeHelpers

        RDLogger.DisableLog("rdApp.*")
    except ImportError:
        return None

    q_mol = Chem.MolFromMol2File(str(query_mol2), removeHs=True, sanitize=True)
    if q_mol is None:
        return None

    # Parse up to max_mols MOL2 blocks from actives_final.mol2.gz
    blocks: list[str] = []
    cur: list[str] = []
    with gzip.open(actives_gz, "rt", errors="replace") as fh:
        for line in fh:
            if line.startswith("@<TRIPOS>MOLECULE"):
                if cur:
                    blocks.append("".join(cur))
                    if len(blocks) >= max_mols:
                        break
                cur = [line]
            elif cur:
                cur.append(line)
        if cur and len(blocks) < max_mols:
            blocks.append("".join(cur))

    mols = []
    for blk in blocks:
        m = Chem.MolFromMol2Block(blk, removeHs=True, sanitize=True)
        if m is not None and m.GetNumConformers() > 0:
            mols.append(m)

    t0 = time.perf_counter()
    scored = 0
    for m in mols:
        o3a = rdMolAlign.GetO3A(m, q_mol)
        o3a.Align()
        _ = 1.0 - rdShapeHelpers.ShapeTanimotoDist(q_mol, m)
        scored += 1
    dt = time.perf_counter() - t0
    return {
        "molecules": scored,
        "elapsed_secs": dt,
        "conformers_per_sec": scored / max(dt, 1e-9),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="PandaROCS DUD-E multi-target benchmark runner")
    parser.add_argument(
        "--bin",
        default=str(Path(__file__).resolve().parent.parent / "target" / "release" / "pandarocs"),
        help="Path to release pandarocs binary",
    )
    parser.add_argument(
        "--cache-dir",
        default="/tmp/pandarocs_dude",
        help="Directory to cache downloaded DUD-E target files",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=[t for t, _ in DEFAULT_TARGETS],
        help="DUD-E target slugs (e.g. pgh2 esr1 egfr aa2ar)",
    )
    parser.add_argument(
        "--rdkit-speed-n",
        type=int,
        default=400,
        help="Number of conformers for head-to-head RDKit O3A speed benchmark (0 to skip)",
    )
    parser.add_argument(
        "--out-json",
        default="",
        help="Optional path to save full JSON benchmark report",
    )
    args = parser.parse_args()

    bin_path = args.bin
    cache = Path(args.cache_dir)
    target_labels = dict(DEFAULT_TARGETS)
    results = []

    print(f"PandaROCS DUD-E Benchmark Runner | Binary: {bin_path}")
    print("=" * 98)

    for slug in args.targets:
        tdir = cache / slug
        base_url = f"https://dude.docking.org/targets/{slug}"
        q_path = tdir / "crystal_ligand.mol2"
        rec_path = tdir / "receptor.pdb"
        act_path = tdir / "actives_final.mol2.gz"
        dec_path = tdir / "decoys_final.mol2.gz"
        prodb_path = tdir / f"{slug}.prodb"
        actives_txt = tdir / "actives_names.txt"

        print(f"\n[{slug.upper()}] {target_labels.get(slug, slug)} — fetching DUD-E files...")
        download_if_missing(f"{base_url}/crystal_ligand.mol2", q_path)
        download_if_missing(f"{base_url}/receptor.pdb", rec_path)
        download_if_missing(f"{base_url}/actives_final.mol2.gz", act_path)
        download_if_missing(f"{base_url}/decoys_final.mol2.gz", dec_path)

        active_names = extract_mol2_names(act_path)
        actives_txt.write_text("\n".join(sorted(active_names)) + "\n")

        # Stream-index actives + decoys into .prodb v2
        if not prodb_path.exists():
            _, idx_err, idx_dt = run_cmd([
                bin_path, "index",
                "-i", str(act_path), str(dec_path),
                "-o", str(prodb_path),
            ])
        else:
            idx_dt = 0.0
        info_out, _, _ = run_cmd([bin_path, "info", str(prodb_path), "--json"])
        db_info = json.loads(info_out)
        n_confs = db_info["num_conformers"]
        n_mols = db_info["num_molecules"]
        print(f"  Indexed {n_confs:,} conformers ({n_mols:,} unique molecules, {len(active_names)} actives)")

        modes = [
            ("Shape-Only", ["--opt-mode", "shape", "--metric", "shape-tanimoto"]),
            ("Combo", ["--opt-mode", "combo", "--metric", "tanimoto-combo"]),
            (
                "Combo+Pocket",
                [
                    "--opt-mode", "combo", "--metric", "tanimoto-combo",
                    "--receptor", str(rec_path), "--pocket-cutoff", "6.0", "--clash-weight", "0.5",
                ],
            ),
        ]

        target_entry = {
            "target": slug,
            "label": target_labels.get(slug, slug),
            "conformers": n_confs,
            "molecules": n_mols,
            "actives_listed": len(active_names),
            "modes": {},
        }

        for mode_name, extra_args in modes:
            hits_tsv = tdir / f"hits_{mode_name.lower().replace('+', '_')}.tsv"
            _, scr_err, wall_s = run_cmd([
                bin_path, "screen",
                "-q", str(q_path),
                "-d", str(prodb_path),
                "--top", "100000",
                "-o", str(hits_tsv),
                *extra_args,
            ])
            eval_out, _, _ = run_cmd([
                bin_path, "eval",
                "--hits", str(hits_tsv),
                "--actives", str(actives_txt),
                "--json",
            ])
            metrics = json.loads(eval_out)
            cps = n_confs / max(wall_s, 1e-6)
            metrics["wall_secs"] = wall_s
            metrics["conformers_per_sec"] = cps
            target_entry["modes"][mode_name] = metrics
            print(
                f"  {mode_name:<13} | ROC-AUC={metrics['roc_auc']:.3f} | "
                f"BEDROC(20)={metrics['bedroc_20']:.3f} | "
                f"EF1%={metrics['ef_1']:5.2f}x | EF5%={metrics['ef_5']:4.2f}x | "
                f"{wall_s:5.2f}s ({cps:,.0f} conf/s)"
            )

        results.append(target_entry)

    rdkit_bench = None
    if args.rdkit_speed_n > 0 and results:
        first_slug = args.targets[0]
        tdir = cache / first_slug
        print(f"\n[RDKit O3A Head-to-Head Speed on {first_slug.upper()} ({args.rdkit_speed_n} conformers)]...")
        rdkit_bench = benchmark_rdkit_speed(
            tdir / "crystal_ligand.mol2",
            tdir / "actives_final.mol2.gz",
            args.rdkit_speed_n,
        )
        if rdkit_bench:
            print(
                f"  RDKit O3A (1 thread): {rdkit_bench['molecules']} confs in "
                f"{rdkit_bench['elapsed_secs']:.2f}s ({rdkit_bench['conformers_per_sec']:.1f} conf/s)"
            )

    summary = {"targets": results, "rdkit_speed": rdkit_bench}
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\nSaved full JSON report to {args.out_json}")


if __name__ == "__main__":
    main()
