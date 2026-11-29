# Changelog

All notable changes to **PandaROCS** are documented in this file.

## [0.1.0] - 2026-11-28

### Added
- **Core Gaussian Engine (`pandarocs-core`)**:
  - Analytical Grant & Pickup (1996) spherical Gaussian molecular volume overlap (`p = 2.7`, Bondi and uniform-carbon radii modes).
  - ROCS Implicit Mills-Dean 6-feature pharmacophore ("color") perception directly from molecular connectivity graphs (`Donor`, `Acceptor`, `Cation`, `Anion`, `Hydrophobe`, `Ring`) with customizable JSON force field overrides.
  - Hardware SIMD kernels: ARM64 NEON (`float32x4_t` FMA) and x86_64 AVX2+FMA (`__m256`) with runtime feature detection and exact `f64` reference cross-validation.
  - Analytical 7D quaternion BFGS optimizer with multi-start inertial alignment (4-start and 10-start modes, plus fast-screen top-start filtering) and full ROCS metric suite (`TanimotoCombo`, `ShapeTanimoto`, `ColorTanimoto`, `RefTverskyCombo`, `FitTverskyCombo`).
  - Zero-copy memory-mapped `.prodb` binary conformer store with 32-byte SIMD-aligned SoA pools, pre-canonicalized principal-axis frames, and mathematically exact Cauchy-Schwarz prefiltering.
  - Native SDF (V2000 & V3000) and Tripos MOL2 readers with `.gz` compression support and aligned pose SDF V2000 writer.
- **CLI (`pandarocs`)**: `index`, `screen`, `align`, `info`, `bench`, and `ui` subcommands.
- **PandaROCS Studio UI (`pandarocs ui`)**: Zero-dependency embedded Rust web studio designed following Apple Human Interface Guidelines (macOS Sequoia / Liquid Glass frosted translucency, adaptive Light & Dark mode, interactive 3D molecular + Gaussian cloud + ROCS pharmacophore sphere overlay, drag-and-drop SDF/MOL2 screening, aligned SDF export, and live workstation SIMD benchmark sheet).
- **Python Bindings (`pandarocs-py`)**: PyO3 + maturin bindings releasing the GIL during parallel screening, with full `.pyi` type stubs.
- **Validation & Benchmarks**: NSAID COX-inhibitor scaffold-hopping dataset, finite-difference gradient tests, Criterion benchmarks, and GitHub Actions CI.
