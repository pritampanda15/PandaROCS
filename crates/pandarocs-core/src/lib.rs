//! **PandaROCS** — High-Performance 3D Gaussian Shape & Pharmacophore ("Color") Virtual Screener.
//!
//! Academic & Non-Commercial Research alternative to OpenEye ROCS + vROCS combining:
//! - Analytical Grant & Pickup (1996) Gaussian molecular volume overlap
//! - Implicit Mills-Dean 6-feature pharmacophore ("color") perception & joint optimization
//! - Receptor binding-pocket exclusion volumes (PDB & mmCIF) with analytical steric clash penalties
//! - Multi-query consensus screening (`Max`, `Mean`, `ReciprocalRank`)
//! - Hardware SIMD kernels (ARM64 NEON & x86_64 AVX2+FMA)
//! - Analytical 7D quaternion BFGS multi-start rigid-body alignment
//! - Zero-copy memory-mapped `.prodb` v2 binary conformer stores + streaming out-of-core indexer
//! - Built-in virtual screening validation metrics (ROC-AUC, BEDROC, EF1%/5%/10%)

pub mod element;
pub mod error;
pub mod exclusion;
pub mod gaussian;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod io;
pub mod math;
pub mod molecule;
pub mod optimizer;
pub mod pharmacophore;
pub mod qsar;
pub mod screener;
pub mod simd;
pub mod store;
pub mod validation;

pub use error::{PandaRocsError, Result};
pub use exclusion::{CanonicalExclusion, ExclusionSphere, ExclusionVolume};
pub use gaussian::{
    cauchy_schwarz_max_tanimoto, ConformerRep, ConformerView, RadiiMode, ScoringParams,
};
#[cfg(feature = "gpu")]
pub use gpu::{probe_gpu_device, GpuDeviceInfo, GpuHit, GpuScreenReport, GpuScreener};
pub use io::{
    parse_mol2, parse_sdf, read_molecules_file, stream_molecules_file, write_sdf, write_sdf_file,
};
pub use math::RigidTransform;
pub use molecule::{Atom, Bond, BondOrder, ColorFeature, ColorForceField, ColorType, Molecule};
pub use optimizer::{
    align_conformers, align_conformers_with_exclusion, align_molecules, AlignConfig, AlignResult,
    AlignScratch, MultiStart, OptMode, ScoreMetric, SimilarityScores,
};
pub use pharmacophore::{assign_color_features, perceive_color_features};
pub use qsar::{
    extract_pic50_from_molecule, format_ic50_nm, ApplicabilityDomain, PotencyPrediction,
    QsarCvMetrics, QsarModel, QsarTrainPoint,
};
pub use screener::{
    screen_prodb, screen_prodb_multi, screen_slice, screen_slice_multi, ConsensusMode,
    ScreenConfig, ScreenHit, ScreenReport,
};
pub use simd::active_simd_backend;
pub use store::{ProdbBuilder, ProdbStats, ProdbStore, ProdbStreamBuilder};
pub use validation::{compute_bedroc, compute_enrichment, EnrichmentMetrics};
