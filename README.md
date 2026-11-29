# PandaROCS

**High-Performance 3D Gaussian Shape & Pharmacophore ("Color") Virtual Screener in Rust**  
*A workstation-scale academic alternative to OpenEye ROCS + vROCS — screening millions of 3D conformers in seconds on a single CPU, complete with Receptor Exclusion Volumes, Multi-Query Consensus, and an Apple HIG / Liquid Glass 3D Web Studio.*

> **Strictly for Academic & Non-Commercial Research Only.**  
> Commercial use is strictly prohibited without a separate commercial license agreement. See [LICENSE](LICENSE).

[![CI](https://github.com/pritampanda15/PandaROCS/actions/workflows/ci.yml/badge.svg)](https://github.com/pritampanda15/PandaROCS/actions/workflows/ci.yml)
[![Python Wheels](https://github.com/pritampanda15/PandaROCS/actions/workflows/python.yml/badge.svg)](https://github.com/pritampanda15/PandaROCS/actions/workflows/python.yml)
[![Rust 1.78+](https://img.shields.io/badge/rust-1.78%2B-orange.svg)](https://www.rust-lang.org/)
[![License: Academic & Non-Commercial Only](https://img.shields.io/badge/license-Academic%20%26%20Non--Commercial%20Only-amber.svg)](LICENSE)

![PandaROCS Studio — Apple HIG / Liquid Glass 3D Shape & Pharmacophore UI](docs/studio-preview.png)

---

## Why PandaROCS?

3D ligand-based shape + pharmacophore ("color") screening is a cornerstone of hit finding, bioisostere replacement, and scaffold hopping—yet commercial suites like OpenEye ROCS / vROCS carry steep licensing fees, while RDKit's 3D alignment (`O3A` / `rdShapeHelpers`) is orders of magnitude too slow for multi-million conformer libraries.

**PandaROCS v0.2** delivers the complete ROCS + vROCS workflow for academic drug discovery in a single zero-dependency Rust binary + Python package:

1. **Analytical Grant & Pickup (1996) Gaussian Volume Overlap** + **ROCS Implicit Mills-Dean 6-Feature Pharmacophore ("Color") Force Field** (`Donor`, `Acceptor`, `Cation`, `Anion`, `Hydrophobe`, `Ring`) perceived directly from SDF/MOL2 graphs, with interactive vROCS-style feature weighting.
2. **Receptor Pocket Exclusion Volumes (`.pdb` / `.cif`)**: Smooth analytical Gaussian steric clash penalties folded directly into the 7D quaternion BFGS objective, preventing aligned hits from clashing into protein pocket walls.
3. **Multi-Query Consensus Screening**: Screen multiple reference ligands simultaneously with `Max`, `Mean`, or **Reciprocal Rank Fusion (`RRF`)**.
4. **Hardware SIMD Fused Overlap + Gradient Kernels**: Native **ARM64 NEON** (`f32x4` FMA) and **x86_64 AVX2+FMA** (`f32x8`) with fast minimax polynomial `exp` and branchless 8-lane Structure-of-Arrays (SoA) padding.
5. **Streaming Out-of-Core `.prodb` v2 Conformer Store + 3D Pose Reconstruction**: Index 100M+ conformers in constant RAM via disk-backed streaming, screen at >120k–445k conf/s over zero-copy `mmap`, skip provably incompatible conformers via exact **Cauchy-Schwarz zero-false-negative prefiltering**, and reconstruct full 3D aligned poses + covalent bonds directly out of `.prodb`.
6. **Apple HIG / Liquid Glass 3D Web Studio (`pandarocs ui`)**: Zero-dependency local web studio opening cleanly blank for your own `.sdf`/`.mol2`/`.gz` uploads or direct local `.prodb` screening, dual Query vs. Hit pharmacophore overlays, pocket exclusion rendering, custom weight editor, keyboard hit navigation, TSV/SDF export, and live workstation SIMD benchmarking.
7. **Built-In Enrichment Evaluation (`pandarocs eval`)**: Exact **ROC-AUC**, **BEDROC($\alpha=20$, $\alpha=80.5$)**, and **EF0.5% / EF1% / EF5% / EF10%** for DUD-E / LIT-PCBA validation.

---

## Architecture

```mermaid
flowchart LR
    A["SDF (V2000/V3000)<br/>MOL2 / .gz"] -->|pandarocs index<br/>streaming out-of-core| B["Pharmacophore Typing<br/>(Implicit Mills-Dean)"]
    B --> C["Inertial PCA Frame<br/>+ Self-Overlaps"]
    C --> D[".prodb v2 Binary Store<br/>(32B-aligned SoA mmap)"]
    Q["Query Ligand(s)<br/>+ Optional Pocket PDB/CIF"] --> E["Exact Cauchy-Schwarz<br/>O(1) Prefilter"]
    D -->|zero-copy slices| E
    E -->|rayon parallel| F["SIMD NEON / AVX2<br/>Shape + Color + Clash"]
    F <--> G["7D Quaternion BFGS<br/>(4 or 10 Inertial Starts)"]
    G --> H["Ranked Hits TSV + Aligned 3D SDF<br/>+ PandaROCS Studio UI"]
```

---

## Measured Workstation Performance

Benchmarked with `pandarocs bench` on a **single 12-core Apple Silicon (ARM64 NEON) laptop** using realistic 22-heavy-atom drug-like conformers with pharmacophore features (no GPU required, prefiltering disabled so every conformer is fully optimized):

| Mode | Multi-Start Policy | Measured Throughput | Time for 1M Conformers |
| :--- | :--- | :---: | :---: |
| **Shape-Only BFGS** (`--opt-mode shape`) | Full 4 inertial starts | **203,984 conf/s** | **4.9 s** |
| **Joint Shape + Color Combo BFGS** (`--opt-mode combo`) | Full 4 inertial starts | **123,577 conf/s** | **8.1 s** |
| **Fast-Screen Combo BFGS** (`--optimize-top-starts 1`) | 4 coarse starts + top-1 BFGS | **445,060 conf/s** | **2.2 s** |

Reproduce on your own workstation:
```bash
cargo build --release
./target/release/pandarocs bench -n 100000 --opt-mode combo
```

### Real Scaffold-Hopping Example (COX-1/2 NSAID Panel)

Querying with **Ibuprofen** against `examples/data/nsaid_panel.sdf`:

| Molecule | Class | `TanimotoCombo` | `ShapeTanimoto` | `ColorTanimoto` | `RefTverskyCombo` |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Ibuprofen_rotated** | Rotated/translated self | **2.0000** | 1.0000 | 1.0000 | 2.0000 |
| **Flurbiprofen** | Active COX scaffold hop (biaryl) | **1.6323** | 0.8627 | 0.7697 | 1.9039 |
| **Naproxen** | Active COX scaffold hop (naphthyl) | **1.2841** | 0.7083 | 0.5758 | 1.6771 |
| **Acetaminophen** | Weak analog (phenol/amide) | **1.0037** | 0.7929 | 0.2108 | 1.0729 |
| **Aspirin** | Smaller COX inhibitor | **0.9396** | 0.6308 | 0.3088 | 1.1976 |
| **Caffeine** | Non-acidic decoy | **0.8077** | 0.6602 | 0.1475 | 0.9887 |

---

## Quick Start

### 1. Build from Source

Requires Rust 1.78+ (`rustup`):

```bash
git clone https://github.com/pritampanda15/PandaROCS.git
cd PandaROCS
cargo build --release
```

The optimized binary is written to `target/release/pandarocs`.

### 2. Interactive Apple HIG Web Studio (`pandarocs ui`)

Launch the built-in zero-dependency **PandaROCS Studio** directly from the Rust binary:

```bash
./target/release/pandarocs ui
# Opens http://127.0.0.1:7878 automatically (pass --no-open or --port 8080 as needed)
```

- Starts cleanly **blank** ready for your `.sdf`, `.mol`, `.mol2`, `.sdf.gz`, `.mol2.gz` uploads, or click **Local .prodb** to screen million-conformer `.prodb` files directly from disk with live 3D hit reconstruction.
- Click **NSAID Demo** anytime to explore the built-in COX-1/2 scaffold-hopping showcase.
- Upload an optional `.pdb` or `.cif` binding pocket for steric exclusion volumes, customize pharmacophore weights in **⚙ Weights**, step through hits with `↑` / `↓`, and export **TSV**, **single SDF**, or **All Top-K Aligned SDF**.

### 3. CLI Usage

**Stream-index millions of conformers in constant RAM (`.sdf`, `.sdf.gz`, `.mol2`, `.mol2.gz` → `.prodb` v2):**
```bash
pandarocs index -i part1.sdf.gz part2.sdf.gz -o library.prodb --chunk-size 10000
pandarocs info library.prodb
```

**Screen with optional multi-query consensus & receptor pocket exclusion volumes:**
```bash
pandarocs screen \
  -q query_ligands.sdf \
  -d library.prodb \
  --receptor pocket.pdb \
  --pocket-cutoff 6.0 \
  --clash-weight 0.5 \
  --fusion max \
  --min-score 1.1 \
  -o hits.tsv \
  --aligned-sdf top_hits_aligned.sdf
```

**Evaluate DUD-E / LIT-PCBA enrichment (ROC-AUC, BEDROC, EF1%/5%/10%):**
```bash
pandarocs eval --hits hits.tsv --actives actives.txt
```

### 4. Python API (`pyo3` + `maturin`) & SMILES Prep

```bash
pip install maturin
maturin develop --release -m crates/pandarocs-py/Cargo.toml
```

```python
import pandarocs

# Optional: generate 3D conformers from SMILES (requires RDKit) directly into .prodb
# pandarocs.prep_from_smiles([("mol1", "CC(C)Cc1ccc(C(C)C(=O)O)cc1")], "lib.prodb", num_confs=25)

query = pandarocs.Molecule.from_file("examples/data/ibuprofen_query.sdf")[0]
pandarocs.Database.build(["examples/data/nsaid_panel.sdf"], "panel.prodb")
db = pandarocs.Database.open("panel.prodb")

# Releases the Python GIL for full multi-core Rust SIMD screening
hits = db.screen(query, top_k=50, metric="tanimoto_combo", opt_mode="combo")
for h in hits[:5]:
    print(h)
```

---

## Feature Comparison

| Capability | PandaROCS v0.2 | RDKit (`O3A` / `rdShapeHelpers`) | OpenEye ROCS + vROCS (CPU) |
| :--- | :---: | :---: | :---: |
| Analytical Grant & Pickup Gaussian overlap | Yes | Approximate / grid | Yes |
| 6-feature Mills-Dean color force field + custom weights | Yes (built-in + UI + JSON) | Crippen / custom | Yes |
| Joint Shape + Color 7D Quaternion BFGS | Yes | Shape or Crippen | Yes |
| Receptor Pocket Exclusion Volumes (PDB / mmCIF) | Yes (analytical clash grad) | No | Yes |
| Multi-Query Consensus (`Max`, `Mean`, `RRF`) | Yes | Manual | Yes |
| Native ARM64 NEON + x86_64 AVX2+FMA SIMD | Yes | No | Yes |
| Streaming Out-of-Core `.prodb` v2 + 3D Pose Recovery | Yes | No | `.oeb` / FastROCS |
| Exact Cauchy-Schwarz Zero-FN Prefilter | Yes | No | — |
| Interactive 3D Studio UI (Apple HIG / Liquid Glass) | Yes (embedded, 0 deps) | No | vROCS (commercial) |
| Built-In Enrichment Suite (ROC-AUC / BEDROC / EF) | Yes | Partial | Separate |
| Multi-core Workstation Throughput | **120k–445k conf/s** | ~0.1k–1k conf/s | ~10k–50k conf/s |
| Cost for Academic Research | **Free (Academic License)** | Free | Commercial / License App |

---

## Repository Structure

```text
PandaROCS/
├── crates/
│   ├── pandarocs-core/   # Analytical Gaussian math, SIMD NEON/AVX2, BFGS, exclusion volumes,
│   │                     # pharmacophores, .prodb v2 streaming store, multi-query screener, BEDROC
│   ├── pandarocs-cli/    # `pandarocs` CLI (`index`, `screen`, `align`, `eval`, `info`, `bench`, `ui`)
│   │                     # + embedded Apple HIG / Liquid Glass Web Studio
│   └── pandarocs-py/     # PyO3/maturin Python bindings, .pyi stubs, and RDKit SMILES prep helper
├── examples/
│   ├── data/             # 3D COX-1/2 NSAID scaffold-hopping validation set
│   ├── python_screen.py  # End-to-end Python API example
│   └── benchmark_enrichment.py # Reproducible DUD-E / LIT-PCBA enrichment benchmark runner
├── docs/
│   ├── ARCHITECTURE.md   # Mathematical derivations, SIMD design, and .prodb binary layout
│   └── studio-preview.png
├── CITATION.cff          # Machine-readable academic citation
└── LICENSE               # PandaROCS Academic Research License v1.0 (Strictly Non-Commercial Only)
```

---

## Testing & Verification

```bash
cargo test --workspace            # 11 test suites: SIMD vs f64, finite-diff grads (shape/combo/clash),
                                  # RMSD, .prodb v2 streaming + 3D recovery, consensus, BEDROC/ROC-AUC
cargo clippy --workspace --all-targets -- -D warnings
cargo bench                       # Criterion microbenchmarks
```

---

## License & Citation

**Strictly Academic & Non-Commercial Research License Only:** PandaROCS is free to use, modify, and distribute solely for **academic, educational, and non-commercial scientific research** under the [PandaROCS Academic Research License v1.0](LICENSE). **Commercial use**—including use by for-profit pharmaceutical/biotech companies, CROs, or commercial SaaS—is **strictly prohibited** without a separate written commercial license agreement.

If you use PandaROCS in academic publications, please cite it via [CITATION.cff](CITATION.cff):

```bibtex
@software{panda2026pandarocs,
  title   = {PandaROCS: High-Performance 3D Gaussian Shape and Pharmacophore Virtual Screener in Rust},
  author  = {Panda, Pritam Kumar},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/pritampanda15/PandaROCS}
}
```
