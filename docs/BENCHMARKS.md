# PandaROCS Benchmarks & DUD-E Validation

All benchmarks below were measured on an **Apple M4 Pro** laptop (12-core ARM64 NEON CPU + Apple M4 Pro Metal GPU) using the exact commands in this repository.

---

## 1. Official DUD-E Multi-Target Virtual Screening Enrichment

Evaluated across **4 diverse DUD-E protein families** (**114,563 real 3D conformers**, **1,842 experimental actives**, property-matched decoys) downloaded directly from `https://dude.docking.org/targets/<target>/` using single crystal-ligand queries (`crystal_ligand.mol2`) and best-conformer-per-molecule ranking:

| Target | Protein Class | Conformers (Actives) | Mode | **ROC-AUC** | **BEDROC($\alpha=20$)** | **EF1%** | **EF5%** | Wall Time | End-to-End Speed |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PGH2** | COX-2 Enzyme | 23,936 (435) | Shape-Only | 0.800 | 0.433 | 23.65× | 7.86× | 0.29 s | 82,731 conf/s |
| **PGH2** | COX-2 Enzyme | 23,936 (435) | **Combo (Shape+Color)** | **0.810** | 0.429 | **23.65×** | **8.00×** | 0.41 s | 58,036 conf/s |
| **PGH2** | COX-2 Enzyme | 23,936 (435) | Combo + Pocket PDB | 0.808 | 0.425 | 23.19× | 7.90× | 1.36 s | 17,662 conf/s |
| **ESR1** | Nuclear Receptor | 21,445 (383) | Shape-Only | 0.813 | 0.535 | 31.51× | 10.44× | 0.34 s | 63,294 conf/s |
| **ESR1** | Nuclear Receptor | 21,445 (383) | **Combo (Shape+Color)** | **0.847** | 0.603 | **35.68×** | **11.90×** | 0.48 s | 44,377 conf/s |
| **ESR1** | Nuclear Receptor | 21,445 (383) | Combo + Pocket PDB | 0.844 | **0.604** | 35.42× | 11.85× | 1.49 s | 14,440 conf/s |
| **EGFR** | Kinase | 36,274 (542) | Shape-Only | 0.733 | 0.360 | 13.82× | 7.60× | 0.65 s | 55,961 conf/s |
| **EGFR** | Kinase | 36,274 (542) | **Combo (Shape+Color)** | **0.783** | 0.428 | **19.54×** | 8.81× | 0.94 s | 38,678 conf/s |
| **EGFR** | Kinase | 36,274 (542) | Combo + Pocket PDB | 0.782 | **0.429** | **19.54×** | **8.85×** | 2.75 s | 13,206 conf/s |
| **AA2AR** | GPCR | 32,908 (482) | Shape-Only | 0.701 | 0.230 | 9.95× | 4.77× | 0.36 s | 91,272 conf/s |
| **AA2AR** | GPCR | 32,908 (482) | **Combo (Shape+Color)** | 0.722 | 0.240 | **10.16×** | **4.77×** | 0.56 s | 59,085 conf/s |
| **AA2AR** | GPCR | 32,908 (482) | **Combo + Pocket PDB** | **0.725** | **0.241** | 9.95× | 4.73× | 1.32 s | 24,997 conf/s |
| **Mean (4 Targets)** | **All 4 Classes** | **114,563 (1,842)** | **Shape-Only** | **0.762** | **0.390** | **19.73×** | **7.67×** | **1.64 s total** | — |
| **Mean (4 Targets)** | **All 4 Classes** | **114,563 (1,842)** | **Combo (Shape+Color)** | **0.791** | **0.425** | **22.26×** | **8.37×** | **2.39 s total** | — |

Key observations:
- **Joint Shape + Color Combo outperforms Shape-Only on every target class**, lifting mean `ROC-AUC` from `0.762` → **`0.791`**, mean `BEDROC(20)` from `0.390` → **`0.425`**, and mean `EF1%` from `19.73×` → **`22.26×`** (notably `+0.050` AUC and `+5.7×` EF1% on EGFR kinase and `+0.034` AUC / `+4.2×` EF1% on ESR1 nuclear receptor).
- Screening all **114,563 conformers** across all 4 targets end-to-end (including `.prodb` mmap, 4-start BFGS alignment, and TSV writing) completes in **2.39 seconds** on CPU.

### Reproduce This Benchmark

```bash
cargo build --release --bin pandarocs
python3 examples/benchmark_dude.py --targets pgh2 esr1 egfr aa2ar
```

---

## 2. Workstation CPU SIMD & Apple Metal GPU Throughput

Measured with `pandarocs bench` on realistic 22-heavy-atom drug-like conformers (prefiltering disabled so every single conformer undergoes full rigid-body alignment) and head-to-head against **RDKit 2026.09.2** (`rdMolAlign.GetO3A` + `rdShapeHelpers.ShapeTanimotoDist`) on DUD-E PGH2 conformers:

| Engine / Backend | Mode | Multi-Start Policy | Measured Speed | Est. Time for 1M Confs | Speedup vs. RDKit O3A (1T) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **RDKit 2026.09.2** (1 thread) | O3A + ShapeTanimoto | Crippen O3A | 152.5 conf/s | 109 min | 1× |
| **PandaROCS CPU NEON** (12T) | Combo (`--opt-mode combo`) | Full 4-start BFGS | 123,577 conf/s | 8.1 s | **810×** |
| **PandaROCS CPU NEON** (12T) | Shape (`--opt-mode shape`) | Full 4-start BFGS | 203,984 conf/s | 4.9 s | **1,338×** |
| **PandaROCS CPU NEON** (12T) | Fast-Screen Combo | 4 coarse + top-1 BFGS | 445,060 conf/s | 2.2 s | **2,918×** |
| **PandaROCS GPU Metal (`wgpu`)** | **Combo (`--gpu`)** | 4 coarse + top-1 GPU SO(3) | **660,746 conf/s** | **1.51 s** | **4,333×** |
| **PandaROCS GPU Metal (`wgpu`)** | **Shape (`--gpu`)** | 4 coarse + top-1 GPU SO(3) | **673,611 conf/s** | **1.48 s** | **4,417×** |

### Reproduce Throughput Benchmarks

```bash
./target/release/pandarocs bench -n 50000 --opt-mode combo
./target/release/pandarocs bench -n 50000 --opt-mode combo --optimize-top-starts 1
./target/release/pandarocs bench -n 50000 --opt-mode combo --gpu
```
