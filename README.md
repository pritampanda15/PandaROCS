# PandaROCS

**High-Performance 3D Gaussian Shape & Pharmacophore ("Color") Virtual Screener in Rust**  
*An open-source academic alternative to OpenEye ROCS capable of screening millions of 3D conformers in seconds on a single CPU workstation.*

[![CI](https://github.com/pandarocs/pandarocs/actions/workflows/ci.yml/badge.svg)](https://github.com/pandarocs/pandarocs/actions/workflows/ci.yml)
[![Python Wheels](https://github.com/pandarocs/pandarocs/actions/workflows/python.yml/badge.svg)](https://github.com/pandarocs/pandarocs/actions/workflows/python.yml)
[![Rust 1.78+](https://img.shields.io/badge/rust-1.78%2B-orange.svg)](https://www.rust-lang.org/)
[![License: Academic](https://img.shields.io/badge/license-Academic%20Research%20Only-blue.svg)](LICENSE)

![PandaROCS Studio — Apple HIG / Liquid Glass 3D Shape & Pharmacophore UI](docs/studio-preview.png)

---

## Why PandaROCS?

3D ligand-based shape + pharmacophore ("color") screening is a cornerstone of hit finding, bioisostere replacement, and scaffold hopping—yet commercial suites like OpenEye ROCS carry steep licensing fees, while RDKit's 3D alignment (`O3A` / `rdShapeHelpers`) is orders of magnitude too slow for multi-million conformer libraries.

**PandaROCS** brings workstation-scale 3D virtual screening to academic drug discovery through four synergistic Rust engineering wins:

1. **Analytical Grant & Pickup (1996) Gaussian Volume Overlap** + **ROCS Implicit Mills-Dean 6-feature Pharmacophore ("Color") Force Field** (`Donor`, `Acceptor`, `Cation`, `Anion`, `Hydrophobe`, `Ring`) perceived directly from SDF/MOL2 graphs with zero external chemistry dependencies.
2. **Hardware SIMD Fused Overlap + Gradient Kernels**: Native **ARM64 NEON** (`f32x4` FMA) and **x86_64 AVX2+FMA** (`f32x8`) with fast minimax polynomial `exp` and branchless 8-lane Structure-of-Arrays (SoA) padding.
3. **Analytical 7D Quaternion BFGS Optimizer**: Exact chain-rule quaternion & translation gradients with a 392-byte L1-resident $7\times 7$ inverse Hessian, multi-start inertial pre-alignment (4-start or 10-start), and **joint Shape + Color (`Combo`) optimization**.
4. **Zero-Copy Memory-Mapped `.prodb` Binary Conformer Store + `rayon`**: Pre-canonicalized principal-axis frames, precomputed self-overlaps, exact **Cauchy-Schwarz zero-false-negative prefiltering**, and lock-free parallel screening across all CPU cores.

---

## Architecture

```mermaid
flowchart LR
    A["SDF (V2000/V3000)<br/>MOL2 / .gz"] -->|pandarocs index| B["Pharmacophore Typing<br/>(Implicit Mills-Dean)"]
    B --> C["Inertial PCA Frame<br/>+ Self-Overlaps"]
    C --> D[".prodb Binary Store<br/>(32B-aligned SoA mmap)"]
    Q["Query 3D Ligand"] --> E["Exact Cauchy-Schwarz<br/>O(1) Prefilter"]
    D -->|zero-copy slices| E
    E -->|rayon parallel| F["SIMD NEON / AVX2<br/>Gaussian Overlap + Grad"]
    F <--> G["7D Quaternion BFGS<br/>(4 or 10 Inertial Starts)"]
    G --> H["Ranked Hits TSV<br/>+ Aligned 3D SDF"]
```

---

## Measured Workstation Performance

Benchmarked with `pandarocs bench` on a **single 12-core Apple Silicon (ARM64 NEON) laptop** using realistic 22-heavy-atom drug-like conformers with pharmacophore features (no GPU required, prefiltering disabled so every conformer is fully optimized):

| Mode | Multi-Start Policy | Measured Throughput | Time for 1M Conformers |
| :--- | :--- | :---: | :---: |
| **Shape-Only BFGS** (`--opt-mode shape`) | Full 4 inertial starts | **203,984 conf/s** | **4.9 s** |
| **Joint Shape + Color Combo BFGS** (`--opt-mode combo`) | Full 4 inertial starts | **123,577 conf/s** | **8.1 s** |
| **Fast-Screen Combo BFGS** (`--optimize-top-starts 1`) | 4 coarse starts + top-1 BFGS | **445,060 conf/s** | **2.2 s** |

Reproduce on your own machine:
```bash
cargo build --release
./target/release/pandarocs bench -n 100000 --opt-mode combo
```

### Real Scaffold-Hopping Example (COX-1/2 NSAID Panel)

Querying with **Ibuprofen** against `examples/data/nsaid_panel.sdf` (`pandarocs align -q examples/data/ibuprofen_query.sdf -f examples/data/nsaid_panel.sdf`):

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

### 1. Build the CLI from Source

Requires Rust 1.78+ (`rustup`):

```bash
git clone https://github.com/pandarocs/pandarocs.git
cd pandarocs
cargo build --release
```

The optimized binary is written to `target/release/pandarocs`.

### 2. Interactive Apple HIG Web Studio (`pandarocs ui`)

Launch the built-in zero-dependency **PandaROCS Studio** directly from the Rust binary (macOS Sequoia / Liquid Glass UI with adaptive Light & Dark mode, interactive 3D molecular + pharmacophore sphere overlay, drag-and-drop `.sdf`/`.mol2` screening, aligned SDF export, and live workstation SIMD benchmarks):

```bash
./target/release/pandarocs ui
# Opens http://127.0.0.1:7878 automatically (pass --no-open or --port 8080 as needed)
```

### 3. CLI Usage

**Pairwise 3D alignment + aligned SDF export:**
```bash
pandarocs align \
  -q examples/data/ibuprofen_query.sdf \
  -f examples/data/nsaid_panel.sdf \
  -o aligned_hits.sdf
```

**Index a conformer library (`.sdf`, `.sdf.gz`, `.mol2`, `.mol2.gz`) into a memory-mapped `.prodb` store:**
```bash
pandarocs index \
  -i library_part1.sdf.gz library_part2.sdf.gz \
  -o library.prodb

pandarocs info library.prodb
```

**Screen a query against a `.prodb` database across all CPU cores:**
```bash
pandarocs screen \
  -q examples/data/ibuprofen_query.sdf \
  -d library.prodb \
  -o hits.tsv \
  --top 500 \
  --metric tanimoto-combo \
  --opt-mode combo \
  --min-score 1.1
```

> **Tip:** Passing `--min-score` automatically activates PandaROCS's mathematically exact **Cauchy-Schwarz upper-bound prefilter**, pruning incompatible conformer volumes/pharmacophores in $O(1)$ with **zero false negatives**.

### 4. Python API (`pyo3` + `maturin`)

```bash
pip install maturin
maturin develop --release -m crates/pandarocs-py/Cargo.toml
```

```python
import pandarocs

query = pandarocs.Molecule.from_file("examples/data/ibuprofen_query.sdf")[0]
panel = pandarocs.Molecule.from_file("examples/data/nsaid_panel.sdf")

# Pairwise alignment (returns aligned 3D pose + full ROCS metrics)
res = pandarocs.align(query, panel[1], opt_mode="combo", starts=4)
print(res)  # AlignResult(tanimoto_combo=1.6323, shape=0.8627, color=0.7697)

# Index and screen millions of conformers via zero-copy mmap (releases Python GIL!)
pandarocs.Database.build(["examples/data/nsaid_panel.sdf"], "panel.prodb")
db = pandarocs.Database.open("panel.prodb")
hits = db.screen(query, top_k=50, metric="tanimoto_combo", opt_mode="combo")
for h in hits[:5]:
    print(h)
```

### 5. Rust Library Usage

Add `pandarocs-core` to your `Cargo.toml` and call `align_molecules`, `ProdbBuilder`, `ProdbStore`, and `screen_prodb`:

```rust
use pandarocs_core::{align_molecules, read_molecules_file, AlignConfig};

let query = &read_molecules_file("examples/data/ibuprofen_query.sdf")?[0];
let fit = &read_molecules_file("examples/data/nsaid_panel.sdf")?[1];
let (result, aligned_mol) = align_molecules(query, fit, &AlignConfig::default())?;
println!("TanimotoCombo = {:.4}", result.scores.tanimoto_combo);
```

---

## Feature Comparison

| Capability | PandaROCS | RDKit (`O3A` / `rdShapeHelpers`) | OpenEye ROCS (CPU) |
| :--- | :---: | :---: | :---: |
| Analytical Grant & Pickup Gaussian overlap | Yes | Approximate / grid | Yes |
| 6-feature Mills-Dean color force field | Yes (built-in + JSON) | Crippen/custom | Yes |
| Joint Shape + Color BFGS optimization | Yes (7D quaternion) | Shape or Crippen | Yes |
| Full ROCS Tanimoto & Tversky Combo metrics | Yes | Partial | Yes |
| Native ARM64 NEON + x86_64 AVX2+FMA SIMD | Yes | No | Yes |
| Memory-mapped zero-copy conformer database | Yes (`.prodb`) | No | `.oeb` / FastROCS |
| Exact Cauchy-Schwarz zero-FN prefilter | Yes | No | — |
| Multi-core workstation throughput | **120k–445k conf/s** | ~0.1k–1k conf/s | ~10k–50k conf/s |
| Cost for Academic Research | **Free** | Free | Commercial / Academic app |

---

## Repository Structure

```text
PandaROCS/
├── crates/
│   ├── pandarocs-core/   # Analytical Gaussian math, SIMD NEON/AVX2, BFGS, pharmacophores, .prodb, rayon screener
│   ├── pandarocs-cli/    # `pandarocs` CLI binary (`index`, `screen`, `align`, `info`, `bench`)
│   └── pandarocs-py/     # PyO3/maturin Python bindings + .pyi type stubs
├── examples/
│   ├── data/             # 3D COX-1/2 NSAID scaffold-hopping validation set
│   └── python_screen.py  # End-to-end Python API example
├── docs/
│   └── ARCHITECTURE.md   # Mathematical derivations, SIMD design, and .prodb binary layout
├── CITATION.cff          # Machine-readable academic citation
└── LICENSE               # PandaROCS Academic Research License v1.0 (Non-Commercial Only)
```

---

## Testing & Verification

```bash
cargo test --workspace            # SIMD vs f64, finite-difference gradients, RMSD, .prodb, scaffold hopping
cargo clippy --workspace --all-targets -- -D warnings
cargo bench                       # Criterion microbenchmarks
```

---

## License & Citation

**Academic Research License Only:** PandaROCS is free to use, modify, and distribute for **academic, educational, and non-commercial scientific research** under the [PandaROCS Academic Research License v1.0](LICENSE). Commercial use (including for-profit pharmaceutical/biotech R&D or paid services) requires a separate commercial license agreement.

If you use PandaROCS in published work, please cite it using the GitHub **"Cite this repository"** button ([CITATION.cff](CITATION.cff)):

```bibtex
@software{pandarocs2026,
  title   = {PandaROCS: High-Performance 3D Gaussian Shape and Pharmacophore Virtual Screener in Rust},
  author  = {PandaROCS Contributors},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/pandarocs/pandarocs}
}
```
