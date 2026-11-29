"""Example: 3D shape + pharmacophore screening with PandaROCS Python bindings."""

from pathlib import Path
import pandarocs


def main() -> None:
    data_dir = Path(__file__).parent / "data"
    query = pandarocs.Molecule.from_file(str(data_dir / "ibuprofen_query.sdf"))[0]
    panel = pandarocs.Molecule.from_file(str(data_dir / "nsaid_panel.sdf"))

    print(f"Active SIMD backend: {pandarocs.simd_backend()}")
    print(f"Query: {query.name} ({query.num_heavy_atoms} heavy atoms)")
    print(f"Perceived color features: {len(query.color_features())}\n")

    print(f"{'Molecule':<22} {'Combo':>8} {'Shape':>8} {'Color':>8} {'Iters':>6}")
    print("-" * 58)
    for fit in panel:
        res = pandarocs.align(query, fit, opt_mode="combo", starts=4)
        print(
            f"{fit.name:<22} {res.tanimoto_combo:8.4f} {res.shape_tanimoto:8.4f} "
            f"{res.color_tanimoto:8.4f} {res.iterations:6d}"
        )

    # Index to .prodb and screen in parallel across all CPU cores (GIL released)
    db_path = data_dir / "nsaid_panel.prodb"
    n_confs = pandarocs.Database.build([str(data_dir / "nsaid_panel.sdf")], str(db_path))
    db = pandarocs.Database.open(str(db_path))
    hits = db.screen(query, top_k=5, metric="tanimoto_combo", opt_mode="combo")
    print(f"\nTop {len(hits)} hits from {n_confs}-conformer .prodb:")
    for h in hits:
        print(f"  #{h.rank} {h.conf_name:<22} Combo={h.tanimoto_combo:.4f} (Shape={h.shape_tanimoto:.4f}, Color={h.color_tanimoto:.4f})")


if __name__ == "__main__":
    main()
