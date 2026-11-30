# Changelog

All notable changes to **PandaROCS** are documented in this file.

## [1.0.0] - 2026-11-29

### Added
- **Hardware GPU Compute Engine (`gpu.rs`, `rocs_gpu.wgsl`, `pandarocs screen --gpu`, `pandarocs bench --gpu`)**: Cross-platform `wgpu` WGSL compute kernel running natively on **Apple Metal**, **Vulkan**, and **DirectX 12** with exact Grant & Pickup shape + Mills-Dean color overlap and analytical SO(3) Lie-algebra optimization — delivering **660k–674k conf/s (1M conformers in 1.5 s)** on Apple M4 Pro Metal, plus live GPU auto-detection and benchmark bar in PandaROCS Studio.
- **Cross-Platform Release Packaging (`release.yml`)**: Automated precompiled archives for macOS ARM64, Linux x86_64, and Windows x86_64 with bundled `LICENSE`, `README.md`, `CITATION.cff`, and `.sha256` checksums.
- **Per-Sphere Query Pharmacophore Editing (vROCS-style)**: Click any individual Query pharmacophore sphere directly in 3D or inside the `Weights` modal to cycle `Normal (1×)` → `Required (2.5×)` → `Muted (0×)` with real-time re-alignment and 3D visual indicators.
- **Official 4-Target DUD-E Virtual Screening Benchmark Suite (`examples/benchmark_dude.py`, `docs/BENCHMARKS.md`)**: Reproducible evaluation across `PGH2`, `ESR1`, `EGFR`, and `AA2AR` (114,563 conformers, 1,842 actives, mean Combo `ROC-AUC = 0.791`, `BEDROC(20) = 0.425`, `EF1% = 22.26×`) and head-to-head throughput comparison vs. RDKit `O3A`.
- **3D-ROCS Gaussian Process Potency Prediction (`qsar.rs`, `pandarocs qsar`, `QsarModel`)**: Positive-definite RBF Gaussian Process over 3D shape + pharmacophore alignment profiles with analytical Rasmussen & Williams Eq. 5.12 Leave-One-Out Cross-Validation (`LOO Q²`, `RMSE`, `MAE`, `Spearman ρ`), posterior uncertainty (`± σ`), `IC50`, `ΔG (kcal/mol)`, steric pocket clash penalty, and 3-tier Applicability Domain (`High`/`Moderate`/`Low`). Includes a 12-compound COX-2 NSAID SAR demo (`examples/data/cox2_sar_train.sdf`).
- **3D Binding-Pocket Residue Mapping & Exclusion Volumes (`exclusion.rs`)**: Native PDB and mmCIF pocket parser + smooth analytical Gaussian steric clash penalty and gradient integrated directly into 7D quaternion BFGS optimization (`--receptor`, `--pocket-cutoff`, `--clash-weight`), plus 3D residue sticks, floating labels (`ARG120`, `TYR355`, `SER530`, etc.), dashed H-bond/clash distance lines, and live Pocket Residue Map in PandaROCS Studio (with 1-click `COX-2 Demo`).
- **Multi-Query Consensus Screening (`screener.rs`)**: Screen multi-query SDF/MOL2 files with `Max`, `Mean`, and Reciprocal Rank Fusion (`RRF`) (`--fusion`).
- **Streaming Out-of-Core `.prodb` v2 Indexer & 3D Pose Reconstruction (`store.rs`)**: Disk-backed `ProdbStreamBuilder` + `stream_molecules_file` for constant-RAM indexing of 100M+ conformers, storing heavy-atom element IDs so aligned 3D poses and covalent bonds are reconstructed directly from `.prodb` (backward-compatible with v1).
- **Dynamic Custom Pharmacophore Weights on `.prodb`**: Custom vROCS color force field weights now recompute self-overlaps and match SDF/MOL2 scores identically on pre-indexed `.prodb` stores.
- **Built-In Virtual Screening Enrichment Suite (`validation.rs`, `pandarocs eval`)**: Exact ROC-AUC, discrete BEDROC($\alpha=20.0$, $\alpha=80.5$), and EF0.5%/1%/5%/10%, plus `examples/benchmark_enrichment.py` for DUD-E / LIT-PCBA benchmarking.
- **Python SMILES Prep Bridge (`pandarocs.prep_from_smiles`)**: Optional RDKit ETKDGv3 + MMFF94 conformer generator directly outputting `.prodb` databases, plus `screen_multi`, `receptor_path`, and `compute_enrichment` in `pandarocs-py`.
- **PandaROCS Studio v0.2 (`pandarocs ui`)**:
  - Prominent **Academic & Non-Commercial Research Only** badge and license footer.
  - Blank-first upload workflow supporting `.sdf`, `.mol`, `.mol2`, `.sdf.gz`, `.mol2.gz`, multi-file library drops, and **direct local `.prodb` path screening** with full 3D pose reconstruction.
  - Optional receptor pocket `.pdb`/`.cif` upload with clash penalty slider and 3D pocket wireframe overlay.
  - Dual **Query (`Q-Color` dashed rings) vs. Hit (`H-Color` filled spheres)** pharmacophore overlay.
  - Interactive **⚙ Weights** vROCS pharmacophore force field editor with presets (`Balanced`, `H-Bond Focus`, `Electrostatic`, `Hydrophobic / Ring`).
  - Interactive **`📊 Landscape`** Shape vs. Color scaffold-hopping & potency scatter plot (quadrant guides, `pIC50` coloring, click-to-select-in-3D).
  - **Multi-Hit 3D Overlay / Compare (`📌` Pin)**: Pin up to 4 aligned hits simultaneously in distinct jewel tones inside the 3D binding pocket.
  - **1-Click `✨ Full COX-2 Showcase`**, live **3D Hover Inspection Tooltips** (atoms, pharmacophores, pocket residues), **2× High-DPI `📷 PNG` publication snapshot export**, real-time **Drug-Likeness & Lipinski Ro5** pills (`Formula`, `MW`, `HBD`, `HBA`, `Rings`, `Ro5 ✓`), and instant **`Combo` / `IC50` / `Shape` / `Color`** hit sorting.
  - Ranked Hits filter bar, `Best/Mol` deduplication toggle, `↑`/`↓` keyboard navigation, **TSV** export, and **All SDF** batch aligned pose export.

## [0.1.0] - 2026-11-28

### Added
- Initial release of `pandarocs-core`, `pandarocs-cli`, `pandarocs-py`, ARM64 NEON + x86_64 AVX2+FMA SIMD kernels, 7D quaternion BFGS, `.prodb` v1, and Apple HIG Web Studio.
