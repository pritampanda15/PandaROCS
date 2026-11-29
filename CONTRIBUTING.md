# Contributing to PandaROCS

Thank you for your interest in contributing to **PandaROCS**!

## Development Setup

```bash
git clone https://github.com/pritampanda15/PandaROCS.git
cd PandaROCS
cargo test --workspace
```

### Python Bindings (optional)

```bash
pip install maturin
maturin develop --release -m crates/pandarocs-py/Cargo.toml
python examples/python_screen.py
```

## Code Quality Checklist

Before opening a pull request, please verify:

1. **Formatting:** `cargo fmt --all -- --check`
2. **Lints:** `cargo clippy --workspace --all-targets -- -D warnings`
3. **Tests:** `cargo test --workspace` (all SIMD, finite-difference gradient, pharmacophore, `.prodb`, and scaffold-hopping tests must pass)
4. **Benchmarks (if touching SIMD/BFGS):** `cargo run --release --bin pandarocs -- bench -n 100000 --opt-mode combo`

## Scientific Accuracy Guidelines

- Any change to SIMD overlap kernels must be verified against the exact `f64` reference (`shape_overlap_and_grad_f64`) to `< 5e-5` relative error.
- Any change to optimization objectives must pass the central finite-difference gradient check across all 7 quaternion + translation parameters.
- Any database prefiltering heuristic enabled by default must either be mathematically exact (zero false negatives, e.g., Cauchy-Schwarz) or clearly documented as opt-in.

## License

By contributing to PandaROCS, you agree that your contributions will be licensed under the repository's Academic Research License (`LICENSE`).
