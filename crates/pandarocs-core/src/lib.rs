//! **PandaROCS** — High-Performance 3D Gaussian Shape & Pharmacophore ("Color") Virtual Screener.
//!
//! An open-source Rust alternative to OpenEye ROCS combining:
//! - Analytical Grant & Pickup (1996) Gaussian molecular volume overlap
//! - Implicit Mills-Dean 6-feature pharmacophore ("color") perception & joint optimization
//! - Hardware SIMD kernels (ARM64 NEON & x86_64 AVX2+FMA)
//! - Analytical 7D quaternion BFGS multi-start rigid-body alignment
//! - Zero-copy memory-mapped `.prodb` binary conformer stores + `rayon` work-stealing parallelism

pub mod element;
pub mod error;
pub mod gaussian;
pub mod io;
pub mod math;
pub mod molecule;
pub mod optimizer;
pub mod pharmacophore;
pub mod screener;
pub mod simd;
pub mod store;

pub use error::{PandaRocsError, Result};
pub use gaussian::{
    cauchy_schwarz_max_tanimoto, ConformerRep, ConformerView, RadiiMode, ScoringParams,
};
pub use io::{parse_mol2, parse_sdf, read_molecules_file, write_sdf, write_sdf_file};
pub use math::RigidTransform;
pub use molecule::{Atom, Bond, BondOrder, ColorFeature, ColorForceField, ColorType, Molecule};
pub use optimizer::{
    align_conformers, align_molecules, AlignConfig, AlignResult, AlignScratch, MultiStart, OptMode,
    ScoreMetric, SimilarityScores,
};
pub use pharmacophore::{assign_color_features, perceive_color_features};
pub use screener::{screen_prodb, screen_slice, ScreenConfig, ScreenHit, ScreenReport};
pub use simd::active_simd_backend;
pub use store::{ProdbBuilder, ProdbStats, ProdbStore};
