mod ui;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use pandarocs_core::{
    active_simd_backend, align_molecules, compute_enrichment, read_molecules_file,
    screen_prodb_multi, screen_slice_multi, stream_molecules_file, write_sdf_file, AlignConfig,
    Atom, Bond, BondOrder, CanonicalExclusion, ColorForceField, ConformerRep, ConsensusMode,
    ExclusionVolume, Molecule, MultiStart, OptMode, ProdbStore, ProdbStreamBuilder, QsarModel,
    RadiiMode, ScoreMetric, ScoringParams, ScreenConfig,
};
use rayon::prelude::*;
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "pandarocs",
    version,
    about = "PandaROCS — Academic 3D Gaussian Shape & Pharmacophore ('Color') Virtual Screener (Non-Commercial Research Only)",
    long_about = None
)]
struct Cli {
    /// Number of worker threads (default: all logical CPU cores).
    #[arg(short = 'j', long, global = true)]
    threads: Option<usize>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, ValueEnum)]
enum CliMetric {
    TanimotoCombo,
    ShapeTanimoto,
    ColorTanimoto,
    RefTverskyCombo,
    FitTverskyCombo,
    ShapeRefTversky,
    ShapeFitTversky,
}

impl From<CliMetric> for ScoreMetric {
    fn from(m: CliMetric) -> Self {
        match m {
            CliMetric::TanimotoCombo => ScoreMetric::TanimotoCombo,
            CliMetric::ShapeTanimoto => ScoreMetric::ShapeTanimoto,
            CliMetric::ColorTanimoto => ScoreMetric::ColorTanimoto,
            CliMetric::RefTverskyCombo => ScoreMetric::RefTverskyCombo,
            CliMetric::FitTverskyCombo => ScoreMetric::FitTverskyCombo,
            CliMetric::ShapeRefTversky => ScoreMetric::ShapeRefTversky,
            CliMetric::ShapeFitTversky => ScoreMetric::ShapeFitTversky,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum CliOptMode {
    Combo,
    Shape,
}

impl From<CliOptMode> for OptMode {
    fn from(m: CliOptMode) -> Self {
        match m {
            CliOptMode::Combo => OptMode::Combo,
            CliOptMode::Shape => OptMode::Shape,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum CliRadii {
    Bondi,
    Carbon,
}

impl From<CliRadii> for RadiiMode {
    fn from(r: CliRadii) -> Self {
        match r {
            CliRadii::Bondi => RadiiMode::Bondi,
            CliRadii::Carbon => RadiiMode::UniformCarbon,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum CliConsensus {
    Max,
    Mean,
    Rrf,
}

impl From<CliConsensus> for ConsensusMode {
    fn from(c: CliConsensus) -> Self {
        match c {
            CliConsensus::Max => ConsensusMode::Max,
            CliConsensus::Mean => ConsensusMode::Mean,
            CliConsensus::Rrf => ConsensusMode::ReciprocalRank,
        }
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Stream-index SDF/MOL2 conformer files into a memory-mapped .prodb v2 binary store (constant RAM).
    Index {
        /// Input SDF/MOL2 files (supports .gz compressed files).
        #[arg(short, long, required = true, num_args = 1..)]
        input: Vec<PathBuf>,

        /// Output .prodb binary database file.
        #[arg(short, long)]
        output: PathBuf,

        /// Heavy-atom VdW radii mode.
        #[arg(long, value_enum, default_value_t = CliRadii::Bondi)]
        radii: CliRadii,

        /// Conformers processed per streaming out-of-core chunk.
        #[arg(long, default_value_t = 10_000)]
        chunk_size: usize,

        /// Optional custom color force field JSON file.
        #[arg(long)]
        color_ff: Option<PathBuf>,
    },

    /// Screen one or more query conformers against a .prodb database or SDF/MOL2 library.
    Screen {
        /// Query molecule file (.sdf, .sdf.gz, .mol2, .mol2.gz; multi-query files use consensus fusion).
        #[arg(short, long)]
        query: PathBuf,

        /// Target database (.prodb) or molecular file (.sdf/.mol2/.gz).
        #[arg(short = 'd', long)]
        database: PathBuf,

        /// Optional receptor binding-pocket file (.pdb or .cif/.mmcif) for steric exclusion volumes.
        #[arg(long)]
        receptor: Option<PathBuf>,

        /// Pocket exclusion shell radius around query ligand in Angstroms.
        #[arg(long, default_value_t = 6.0)]
        pocket_cutoff: f32,

        /// Steric clash penalty weight inside BFGS optimization when --receptor is supplied.
        #[arg(long, default_value_t = 0.5)]
        clash_weight: f32,

        /// Multi-query consensus fusion strategy (max, mean, rrf).
        #[arg(long, value_enum, default_value_t = CliConsensus::Max)]
        fusion: CliConsensus,

        /// Output TSV hits table (prints to stdout if omitted).
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Optional aligned 3D poses output (.sdf) — works with both SDF/MOL2 and .prodb v2!
        #[arg(long)]
        aligned_sdf: Option<PathBuf>,

        /// Maximum number of top hits to report.
        #[arg(long, default_value_t = 100)]
        top: usize,

        /// Ranking metric.
        #[arg(long, value_enum, default_value_t = CliMetric::TanimotoCombo)]
        metric: CliMetric,

        /// Optimization objective (combo = joint shape+color, shape = shape-only).
        #[arg(long, value_enum, default_value_t = CliOptMode::Combo)]
        opt_mode: CliOptMode,

        /// Number of inertial multi-starts (4 or 10).
        #[arg(long, default_value_t = 4)]
        starts: usize,

        /// Fast-screen: only optimize the top-N coarse starts (e.g., 1 or 2).
        #[arg(long)]
        optimize_top_starts: Option<usize>,

        /// Minimum rank score cutoff (enables exact zero-false-negative Cauchy-Schwarz pruning).
        #[arg(long, default_value_t = 0.0)]
        min_score: f32,

        /// Report all matching conformers instead of best conformer per molecule.
        #[arg(long, default_value_t = false)]
        all_conformers: bool,

        /// Optional custom color force field JSON file.
        #[arg(long)]
        color_ff: Option<PathBuf>,

        /// Accelerate screening on hardware GPU via wgpu (Apple Metal / Vulkan / DirectX 12).
        #[arg(long, default_value_t = false)]
        gpu: bool,
    },

    /// Align two 3D molecules and report full ROCS similarity metrics + aligned SDF.
    Align {
        /// Reference / query molecule (.sdf or .mol2).
        #[arg(short, long)]
        query: PathBuf,

        /// Fit / database molecule (.sdf or .mol2).
        #[arg(short, long)]
        fit: PathBuf,

        /// Optional output SDF file with aligned pose(s).
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Optimization objective.
        #[arg(long, value_enum, default_value_t = CliOptMode::Combo)]
        opt_mode: CliOptMode,

        /// Number of inertial multi-starts (4 or 10).
        #[arg(long, default_value_t = 4)]
        starts: usize,

        /// Output JSON instead of human-readable summary.
        #[arg(long, default_value_t = false)]
        json: bool,
    },

    /// Evaluate virtual screening enrichment (ROC-AUC, BEDROC, EF1%/5%/10%) on a hits TSV.
    Eval {
        /// Screening hits TSV file produced by `pandarocs screen`.
        #[arg(long)]
        hits: PathBuf,

        /// File listing active molecule IDs (one per line).
        #[arg(long)]
        actives: Option<PathBuf>,

        /// Match active molecules by name prefix (e.g., "CHEMBL" or "ACTIVE_").
        #[arg(long)]
        active_prefix: Option<String>,

        /// Score column index (0-based, default 4 = TanimotoCombo).
        #[arg(long, default_value_t = 4)]
        score_col: usize,

        /// Output JSON instead of formatted summary.
        #[arg(long, default_value_t = false)]
        json: bool,
    },

    /// Train a 3D-ROCS Gaussian Process QSAR model on labeled SDFs and predict pIC50 / IC50 ± uncertainty.
    Qsar {
        /// Labeled training SDF containing experimental potency SD tags (e.g., <pIC50> or <IC50_nM>).
        #[arg(short = 't', long)]
        train: PathBuf,

        /// Candidate molecules (.sdf, .sdf.gz, .mol2) to predict potency for.
        #[arg(short = 'l', long)]
        library: PathBuf,

        /// Optional SD tag name holding pIC50 / IC50 (auto-detects pIC50, IC50_nM, IC50_uM, pKi if omitted).
        #[arg(long)]
        tag: Option<String>,

        /// Optimization objective used for 3D-ROCS kernel alignments.
        #[arg(long, value_enum, default_value_t = CliOptMode::Combo)]
        opt_mode: CliOptMode,

        /// Output TSV predictions table (prints to stdout if omitted).
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Output JSON summary including LOO-CV diagnostics and predictions.
        #[arg(long, default_value_t = false)]
        json: bool,
    },

    /// Display metadata and storage statistics for a .prodb binary conformer store.
    Info {
        /// Path to .prodb file.
        database: PathBuf,

        /// Output JSON.
        #[arg(long, default_value_t = false)]
        json: bool,
    },

    /// Run a built-in workstation throughput benchmark on synthetic drug-like conformers.
    Bench {
        /// Number of synthetic drug-like conformers to screen.
        #[arg(short = 'n', long, default_value_t = 50_000)]
        conformers: usize,

        /// Heavy atoms per synthetic conformer.
        #[arg(long, default_value_t = 22)]
        atoms: usize,

        /// Optimization mode to benchmark.
        #[arg(long, value_enum, default_value_t = CliOptMode::Combo)]
        opt_mode: CliOptMode,

        /// Optional fast-screen top starts (1..=4).
        #[arg(long)]
        optimize_top_starts: Option<usize>,

        /// Run benchmark on hardware GPU via wgpu (Apple Metal / Vulkan / DirectX 12).
        #[arg(long, default_value_t = false)]
        gpu: bool,
    },

    /// Launch the interactive Apple HIG / Liquid Glass 3D screening web studio (Academic Use Only).
    Ui {
        /// Bind host address.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// TCP port for the local web studio.
        #[arg(short, long, default_value_t = 7878)]
        port: u16,

        /// Do not automatically open the system browser.
        #[arg(long, default_value_t = false)]
        no_open: bool,
    },
}

fn load_color_ff(path: &Option<PathBuf>) -> Result<ColorForceField> {
    match path {
        Some(p) => {
            let txt = std::fs::read_to_string(p)
                .with_context(|| format!("failed reading color force field {}", p.display()))?;
            let cff: ColorForceField = serde_json::from_str(&txt)
                .with_context(|| format!("invalid color force field JSON in {}", p.display()))?;
            Ok(cff)
        }
        None => Ok(ColorForceField::implicit_mills_dean()),
    }
}

fn parse_starts(n: usize) -> Result<MultiStart> {
    match n {
        4 => Ok(MultiStart::Four),
        10 => Ok(MultiStart::Ten),
        _ => bail!("--starts must be 4 or 10 (got {n})"),
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if let Some(threads) = cli.threads {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build_global()
            .context("failed to configure rayon thread pool")?;
    }

    match cli.command {
        Commands::Index {
            input,
            output,
            radii,
            chunk_size,
            color_ff,
        } => {
            let t0 = Instant::now();
            let cff = load_color_ff(&color_ff)?;
            let params = ScoringParams {
                radii_mode: radii.into(),
                color_ff: cff,
                ..ScoringParams::default()
            };

            let mut builder = ProdbStreamBuilder::new(params, &output)?;
            let mut total_added = 0usize;
            let mut total_skipped = 0usize;

            for path in &input {
                stream_molecules_file(path, chunk_size, |chunk| {
                    let (added, skipped) = builder.push_molecules_parallel(chunk)?;
                    total_added += added;
                    total_skipped += skipped;
                    Ok(())
                })
                .with_context(|| format!("failed streaming {}", path.display()))?;
            }

            let stats = builder
                .finish(&output)
                .with_context(|| format!("failed finalizing {}", output.display()))?;

            let elapsed = t0.elapsed().as_secs_f64();
            eprintln!(
                "Stream-indexed {} conformers ({} molecules, {} skipped) -> {} (v{}, {:.2} MB) in {:.2}s ({:.0} conf/s)",
                total_added,
                stats.num_molecules,
                total_skipped,
                output.display(),
                stats.version,
                stats.file_size_bytes as f64 / (1024.0 * 1024.0),
                elapsed,
                total_added as f64 / elapsed.max(1e-6),
            );
            Ok(())
        }

        Commands::Screen {
            query,
            database,
            receptor,
            pocket_cutoff,
            clash_weight,
            fusion,
            output,
            aligned_sdf,
            top,
            metric,
            opt_mode,
            starts,
            optimize_top_starts,
            min_score,
            all_conformers,
            color_ff,
            gpu,
        } => {
            let cff = load_color_ff(&color_ff)?;
            let queries = read_molecules_file(&query)
                .with_context(|| format!("failed reading query {}", query.display()))?;
            if queries.is_empty() {
                bail!("query file {} contains no molecules", query.display());
            }

            let db_ext = database
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();

            let mut scoring = ScoringParams {
                color_ff: cff.clone(),
                ..ScoringParams::default()
            };

            let mut align_cfg = AlignConfig {
                opt_mode: opt_mode.into(),
                starts: parse_starts(starts)?,
                rank_metric: metric.into(),
                optimize_top_starts,
                clash_weight: if receptor.is_some() {
                    clash_weight
                } else {
                    0.0
                },
                scoring: scoring.clone(),
                ..AlignConfig::default()
            };

            let mut screen_cfg = ScreenConfig {
                align: align_cfg.clone(),
                top_k: top,
                min_score,
                best_per_mol: !all_conformers,
                use_cauchy_schwarz_prefilter: true,
                consensus: fusion.into(),
            };

            eprintln!(
                "PandaROCS v{} | SIMD: {} | Threads: {} | Queries: {} ({:?})",
                env!("CARGO_PKG_VERSION"),
                active_simd_backend(),
                rayon::current_num_threads(),
                queries.len(),
                screen_cfg.consensus
            );

            let build_exclusions =
                |q_reps: &[ConformerRep]| -> Result<Option<Vec<Option<CanonicalExclusion>>>> {
                    if let Some(ref rec_path) = receptor {
                        let mut excls = Vec::with_capacity(queries.len());
                        let mut total_spheres = 0usize;
                        for (qm, qr) in queries.iter().zip(q_reps.iter()) {
                            let ev =
                                ExclusionVolume::from_receptor_file(rec_path, qm, pocket_cutoff)
                                    .with_context(|| {
                                        format!("failed reading receptor {}", rec_path.display())
                                    })?;
                            total_spheres += ev.len();
                            excls.push(if ev.is_empty() {
                                None
                            } else {
                                Some(ev.to_canonical(&qr.orig_to_canonical))
                            });
                        }
                        eprintln!(
                        "Loaded receptor exclusion volume: {} pocket spheres (cutoff {:.1} Å, clash weight {:.2})",
                        total_spheres, pocket_cutoff, clash_weight
                    );
                        Ok(Some(excls))
                    } else {
                        Ok(None)
                    }
                };

            let (report, aligned_export_mols) = if db_ext == "prodb" {
                let store = ProdbStore::open(&database)
                    .with_context(|| format!("failed opening {}", database.display()))?;
                let st = store.stats();
                scoring.radii_mode = st.radii_mode;
                scoring.gaussian_p = st.gaussian_p;
                align_cfg.scoring = scoring.clone();
                screen_cfg.align = align_cfg;

                let q_reps: Vec<ConformerRep> = queries
                    .iter()
                    .map(|q| ConformerRep::from_molecule(q, &scoring))
                    .collect::<pandarocs_core::Result<Vec<_>>>()?;
                let excls = build_exclusions(&q_reps)?;
                let report = if gpu && excls.is_none() && q_reps.len() == 1 {
                    #[cfg(feature = "gpu")]
                    {
                        match pandarocs_core::GpuScreener::new() {
                            Ok(screener) => {
                                eprintln!(
                                    "GPU Screening enabled: {} ({})",
                                    screener.info.name, screener.info.backend
                                );
                                screener.screen_prodb(&q_reps[0], &store, &screen_cfg)?
                            }
                            Err(err) => {
                                eprintln!("GPU unavailable ({err}); falling back to CPU SIMD.");
                                screen_prodb_multi(&q_reps, excls.as_deref(), &store, &screen_cfg)
                            }
                        }
                    }
                    #[cfg(not(feature = "gpu"))]
                    {
                        eprintln!("Binary built without 'gpu' feature; using CPU SIMD.");
                        screen_prodb_multi(&q_reps, excls.as_deref(), &store, &screen_cfg)
                    }
                } else {
                    if gpu {
                        eprintln!("Note: --gpu currently accelerates single-query non-receptor screening; using CPU SIMD.");
                    }
                    screen_prodb_multi(&q_reps, excls.as_deref(), &store, &screen_cfg)
                };

                let export = if aligned_sdf.is_some() {
                    let mut out_mols = Vec::with_capacity(report.hits.len());
                    for hit in &report.hits {
                        let mut m = store.reconstruct_aligned_molecule(
                            hit.conf_index,
                            &hit.transform,
                            &cff,
                        );
                        attach_hit_tags(&mut m, hit);
                        out_mols.push(m);
                    }
                    Some(out_mols)
                } else {
                    None
                };
                (report, export)
            } else {
                let q_reps: Vec<ConformerRep> = queries
                    .iter()
                    .map(|q| ConformerRep::from_molecule(q, &scoring))
                    .collect::<pandarocs_core::Result<Vec<_>>>()?;
                let excls = build_exclusions(&q_reps)?;
                let lib_mols = read_molecules_file(&database)
                    .with_context(|| format!("failed reading library {}", database.display()))?;
                let lib_reps: Vec<ConformerRep> = lib_mols
                    .par_iter()
                    .filter_map(|m| ConformerRep::from_molecule(m, &scoring).ok())
                    .collect();
                let report = if gpu && excls.is_none() && q_reps.len() == 1 {
                    #[cfg(feature = "gpu")]
                    {
                        match pandarocs_core::GpuScreener::new() {
                            Ok(screener) => {
                                eprintln!(
                                    "GPU Screening enabled: {} ({})",
                                    screener.info.name, screener.info.backend
                                );
                                screener.screen_slice_report(&q_reps[0], &lib_reps, &screen_cfg)?
                            }
                            Err(err) => {
                                eprintln!("GPU unavailable ({err}); falling back to CPU SIMD.");
                                screen_slice_multi(
                                    &q_reps,
                                    excls.as_deref(),
                                    &lib_reps,
                                    &screen_cfg,
                                )
                            }
                        }
                    }
                    #[cfg(not(feature = "gpu"))]
                    {
                        eprintln!("Binary built without 'gpu' feature; using CPU SIMD.");
                        screen_slice_multi(&q_reps, excls.as_deref(), &lib_reps, &screen_cfg)
                    }
                } else {
                    if gpu {
                        eprintln!("Note: --gpu currently accelerates single-query non-receptor screening; using CPU SIMD.");
                    }
                    screen_slice_multi(&q_reps, excls.as_deref(), &lib_reps, &screen_cfg)
                };

                let export = if aligned_sdf.is_some() {
                    let mut out_mols = Vec::with_capacity(report.hits.len());
                    for hit in &report.hits {
                        if let Some(m) = lib_mols.get(hit.conf_index) {
                            let mut tr =
                                m.transformed(hit.transform.rotation_matrix(), hit.transform.trans);
                            attach_hit_tags(&mut tr, hit);
                            out_mols.push(tr);
                        }
                    }
                    Some(out_mols)
                } else {
                    None
                };
                (report, export)
            };

            eprintln!(
                "Screened {} conformers ({} evaluated, {} pruned via Cauchy-Schwarz) in {:.3}s -> {:.0} conf/s",
                report.total_conformers,
                report.conformers_evaluated,
                report.conformers_pruned,
                report.elapsed_secs,
                report.conformers_per_sec
            );

            let mut out: Box<dyn Write> = match &output {
                Some(p) => Box::new(BufWriter::new(File::create(p)?)),
                None => Box::new(BufWriter::new(std::io::stdout())),
            };

            writeln!(
                out,
                "Rank\tName\tMolecule\tQuery\tTanimotoCombo\tShapeTanimoto\tColorTanimoto\tRefTverskyCombo\tFitTverskyCombo\tClashScore"
            )?;
            for hit in &report.hits {
                writeln!(
                    out,
                    "{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}",
                    hit.rank,
                    hit.conf_name,
                    hit.mol_name,
                    hit.query_name,
                    hit.scores.tanimoto_combo,
                    hit.scores.shape_tanimoto,
                    hit.scores.color_tanimoto,
                    hit.scores.ref_tversky_combo,
                    hit.scores.fit_tversky_combo,
                    hit.scores.clash_score,
                )?;
            }
            out.flush()?;

            if let (Some(sdf_path), Some(aligned_out)) = (aligned_sdf, aligned_export_mols) {
                write_sdf_file(&sdf_path, &aligned_out)?;
                eprintln!(
                    "Wrote {} aligned 3D poses to {}",
                    aligned_out.len(),
                    sdf_path.display()
                );
            }

            Ok(())
        }

        Commands::Align {
            query,
            fit,
            output,
            opt_mode,
            starts,
            json,
        } => {
            let queries = read_molecules_file(&query)?;
            let fits = read_molecules_file(&fit)?;
            if queries.is_empty() || fits.is_empty() {
                bail!("query and fit files must each contain at least one molecule");
            }
            let cfg = AlignConfig {
                opt_mode: opt_mode.into(),
                starts: parse_starts(starts)?,
                ..AlignConfig::default()
            };

            let mut aligned_mols = Vec::with_capacity(fits.len());
            let mut results = Vec::with_capacity(fits.len());

            for f in &fits {
                let (res, aligned) = align_molecules(&queries[0], f, &cfg)?;
                results.push((f.name.clone(), res));
                aligned_mols.push(aligned);
            }

            if json {
                let payload: Vec<_> = results
                    .iter()
                    .map(|(name, res)| {
                        serde_json::json!({
                            "query": queries[0].name,
                            "fit": name,
                            "scores": res.scores,
                            "iterations": res.iterations,
                        })
                    })
                    .collect();
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                println!(
                    "{:<24} {:>13} {:>13} {:>13} {:>14} {:>6}",
                    "Molecule",
                    "TanimotoCombo",
                    "ShapeTanimoto",
                    "ColorTanimoto",
                    "RefTverskyCmb",
                    "Iters"
                );
                println!("{}", "-".repeat(88));
                for (name, res) in &results {
                    println!(
                        "{:<24} {:>13.4} {:>13.4} {:>13.4} {:>14.4} {:>6}",
                        name,
                        res.scores.tanimoto_combo,
                        res.scores.shape_tanimoto,
                        res.scores.color_tanimoto,
                        res.scores.ref_tversky_combo,
                        res.iterations
                    );
                }
            }

            if let Some(out_path) = output {
                write_sdf_file(&out_path, &aligned_mols)?;
                eprintln!("Wrote aligned poses to {}", out_path.display());
            }
            Ok(())
        }

        Commands::Eval {
            hits,
            actives,
            active_prefix,
            score_col,
            json,
        } => {
            if actives.is_none() && active_prefix.is_none() {
                bail!("provide either --actives <file> or --active-prefix <prefix>");
            }
            let mut active_set: HashSet<String> = HashSet::new();
            if let Some(act_path) = actives {
                let f = File::open(&act_path).with_context(|| {
                    format!("failed opening actives file {}", act_path.display())
                })?;
                for line in BufReader::new(f).lines() {
                    let s = line?.trim().to_string();
                    if !s.is_empty() && !s.starts_with('#') {
                        active_set.insert(s);
                    }
                }
            }

            let f = File::open(&hits)
                .with_context(|| format!("failed opening hits TSV {}", hits.display()))?;
            let mut scored = Vec::new();
            for (idx, line_res) in BufReader::new(f).lines().enumerate() {
                let line = line_res?;
                if idx == 0 && line.starts_with("Rank\t") {
                    continue;
                }
                let cols: Vec<&str> = line.split('\t').collect();
                if cols.len() <= score_col || cols.len() < 3 {
                    continue;
                }
                let conf_name = cols[1].trim();
                let mol_name = cols[2].trim();
                if let Ok(score) = cols[score_col].trim().parse::<f32>() {
                    let is_act = active_set.contains(conf_name)
                        || active_set.contains(mol_name)
                        || active_prefix
                            .as_deref()
                            .is_some_and(|p| conf_name.starts_with(p) || mol_name.starts_with(p));
                    scored.push((score, is_act));
                }
            }

            let m = compute_enrichment(&scored);
            if json {
                println!("{}", serde_json::to_string_pretty(&m)?);
            } else {
                println!("PandaROCS Enrichment Evaluation ({})", hits.display());
                println!(
                    "  Total compounds : {} ({} actives, {} decoys)",
                    m.total, m.actives, m.decoys
                );
                println!("  ROC-AUC         : {:.4}", m.roc_auc);
                println!("  BEDROC (a=20.0) : {:.4}", m.bedroc_20);
                println!("  BEDROC (a=80.5) : {:.4}", m.bedroc_80_5);
                println!("  EF 0.5%         : {:.2}x", m.ef_0_5);
                println!("  EF 1%           : {:.2}x", m.ef_1);
                println!("  EF 5%           : {:.2}x", m.ef_5);
                println!("  EF 10%          : {:.2}x", m.ef_10);
            }
            Ok(())
        }

        Commands::Qsar {
            train,
            library,
            tag,
            opt_mode,
            output,
            json,
        } => {
            let t0 = Instant::now();
            let train_mols = read_molecules_file(&train)
                .with_context(|| format!("failed reading training SDF {}", train.display()))?;
            let lib_mols = read_molecules_file(&library).with_context(|| {
                format!("failed reading candidate library {}", library.display())
            })?;
            let scoring = ScoringParams::default();
            let model = QsarModel::fit_from_molecules(
                &train_mols,
                tag.as_deref(),
                &scoring,
                opt_mode.into(),
            )
            .context("failed fitting 3D-ROCS GP QSAR model")?;
            let mut preds = model.predict_molecules(&lib_mols, None)?;
            preds.sort_by(|a, b| b.pred_pic50.total_cmp(&a.pred_pic50));

            let cv = &model.cv_metrics;
            eprintln!(
                "3D-ROCS GP QSAR trained on {} compounds in {:.2}s | LOO Q2 = {:.3} | RMSE = {:.3} | MAE = {:.3} | Spearman rho = {:.3}",
                cv.n_train,
                t0.elapsed().as_secs_f64(),
                cv.loo_q2,
                cv.loo_rmse,
                cv.loo_mae,
                cv.spearman_rho
            );

            if json {
                let payload = serde_json::json!({
                    "cv_metrics": cv,
                    "predictions": preds,
                });
                println!("{}", serde_json::to_string_pretty(&payload)?);
            } else {
                let mut out: Box<dyn Write> = match &output {
                    Some(p) => Box::new(BufWriter::new(File::create(p)?)),
                    None => Box::new(BufWriter::new(std::io::stdout())),
                };
                writeln!(
                    out,
                    "Rank\tName\tPred_pIC50\tUncertainty\tPred_IC50\tPred_dG_kcal\tNearest_Train\tNearest_Combo\tApplicability"
                )?;
                for (i, p) in preds.iter().enumerate() {
                    writeln!(
                        out,
                        "{}\t{}\t{:.3}\t{:.3}\t{}\t{:.2}\t{}\t{:.4}\t{}",
                        i + 1,
                        p.name,
                        p.pred_pic50,
                        p.uncertainty_pic50,
                        p.pred_ic50_display,
                        p.pred_dg_kcal,
                        p.nearest_train_name,
                        p.nearest_train_combo,
                        p.applicability.as_str(),
                    )?;
                }
                out.flush()?;
            }
            Ok(())
        }

        Commands::Info { database, json } => {
            let store = ProdbStore::open(&database)?;
            let stats = store.stats();
            if json {
                println!("{}", serde_json::to_string_pretty(&stats)?);
            } else {
                println!("PandaROCS Conformer Store: {}", database.display());
                println!("  Format version   : {}", stats.version);
                println!("  Conformers       : {}", stats.num_conformers);
                println!("  Unique molecules : {}", stats.num_molecules);
                println!(
                    "  Total heavy atoms: {} ({:.1} avg/conf)",
                    stats.total_atoms, stats.avg_atoms_per_conf
                );
                println!(
                    "  Color features   : {} ({:.1} avg/conf)",
                    stats.total_colors, stats.avg_colors_per_conf
                );
                println!("  Radii mode       : {:?}", stats.radii_mode);
                println!("  Gaussian p       : {:.3}", stats.gaussian_p);
                println!(
                    "  File size        : {:.2} MB",
                    stats.file_size_bytes as f64 / (1024.0 * 1024.0)
                );
            }
            Ok(())
        }

        Commands::Bench {
            conformers,
            atoms,
            opt_mode,
            optimize_top_starts,
            gpu,
        } => run_builtin_benchmark(conformers, atoms, opt_mode.into(), optimize_top_starts, gpu),

        Commands::Ui {
            host,
            port,
            no_open,
        } => ui::run_ui_server(&host, port, !no_open),
    }
}

fn attach_hit_tags(mol: &mut Molecule, hit: &pandarocs_core::ScreenHit) {
    mol.properties
        .insert("PandaROCS_Query".into(), hit.query_name.clone());
    mol.properties.insert(
        "PandaROCS_TanimotoCombo".into(),
        format!("{:.4}", hit.scores.tanimoto_combo),
    );
    mol.properties.insert(
        "PandaROCS_ShapeTanimoto".into(),
        format!("{:.4}", hit.scores.shape_tanimoto),
    );
    mol.properties.insert(
        "PandaROCS_ColorTanimoto".into(),
        format!("{:.4}", hit.scores.color_tanimoto),
    );
    if hit.scores.clash_score > 0.0 {
        mol.properties.insert(
            "PandaROCS_ClashScore".into(),
            format!("{:.4}", hit.scores.clash_score),
        );
    }
}

fn run_builtin_benchmark(
    num_conformers: usize,
    num_atoms: usize,
    opt_mode: OptMode,
    optimize_top_starts: Option<usize>,
    use_gpu: bool,
) -> Result<()> {
    eprintln!(
        "PandaROCS Benchmark | SIMD: {} | Threads: {}",
        active_simd_backend(),
        rayon::current_num_threads()
    );
    eprintln!(
        "Generating {} synthetic drug-like conformers (~{} heavy atoms, ~6 color features)...",
        num_conformers, num_atoms
    );

    let params = ScoringParams::default();
    let query_mol = synthesize_druglike_molecule(0, num_atoms);
    let query_rep = ConformerRep::from_molecule(&query_mol, &params)?;

    let t_gen = Instant::now();
    let library: Vec<ConformerRep> = (0..num_conformers)
        .into_par_iter()
        .map(|i| {
            let m = synthesize_druglike_molecule(i as u64 + 1, num_atoms);
            ConformerRep::from_molecule(&m, &params).unwrap()
        })
        .collect();
    eprintln!(
        "Generated & canonicalized {} conformers in {:.2}s",
        library.len(),
        t_gen.elapsed().as_secs_f64()
    );

    if use_gpu {
        #[cfg(feature = "gpu")]
        {
            let screener = pandarocs_core::GpuScreener::new()?;
            let refine_starts = optimize_top_starts.unwrap_or(1).clamp(1, 4) as u32;
            // Warm-up dispatch so shader compilation is excluded from steady-state timing
            let _ = screener.screen_slice(
                &query_rep,
                &library[..library.len().min(64)],
                opt_mode,
                &params.color_ff,
                refine_starts,
                16,
            )?;
            let rep = screener.screen_slice(
                &query_rep,
                &library,
                opt_mode,
                &params.color_ff,
                refine_starts,
                16,
            )?;
            println!(
                "\nGPU Benchmark Results ({} — {}):",
                rep.device.name, rep.device.backend
            );
            println!("  Mode                 : {:?}", opt_mode);
            println!(
                "  Multi-start policy   : 4 coarse starts + top-{} GPU analytical SO(3) ascent",
                refine_starts
            );
            println!("  Conformers screened  : {}", rep.total_conformers);
            println!("  GPU kernel time      : {:.3} s", rep.gpu_compute_secs);
            println!("  End-to-end time      : {:.3} s", rep.total_secs);
            println!(
                "  GPU compute speed    : {:.0} conf/s  (1M in {:.2} s)",
                rep.compute_conformers_per_sec,
                1_000_000.0 / rep.compute_conformers_per_sec.max(1.0)
            );
            println!(
                "  End-to-end speed     : {:.0} conf/s  (1M in {:.2} s)",
                rep.end_to_end_conformers_per_sec,
                1_000_000.0 / rep.end_to_end_conformers_per_sec.max(1.0)
            );
            return Ok(());
        }
        #[cfg(not(feature = "gpu"))]
        {
            bail!(
                "This binary was built without the 'gpu' feature. Rebuild with `--features gpu`."
            );
        }
    }

    let cfg = ScreenConfig {
        align: AlignConfig {
            opt_mode,
            starts: MultiStart::Four,
            optimize_top_starts,
            scoring: params,
            ..AlignConfig::default()
        },
        top_k: 20,
        min_score: 0.0,
        best_per_mol: false,
        use_cauchy_schwarz_prefilter: false,
        consensus: ConsensusMode::Max,
    };

    let report = pandarocs_core::screen_slice(&query_rep, &library, &cfg);
    println!("\nBenchmark Results:");
    println!("  Mode                 : {:?}", opt_mode);
    println!(
        "  Multi-start policy   : 4 inertial starts (optimize_top={:?})",
        optimize_top_starts
    );
    println!("  Conformers screened  : {}", report.total_conformers);
    println!("  Wall time            : {:.3} s", report.elapsed_secs);
    println!(
        "  Throughput           : {:.0} conformers/sec",
        report.conformers_per_sec
    );
    println!(
        "  Est. 1M conformers   : {:.1} s",
        1_000_000.0 / report.conformers_per_sec.max(1.0)
    );
    if let Some(top1) = report.hits.first() {
        println!(
            "  Top hit              : {} (Combo={:.4}, Shape={:.4}, Color={:.4})",
            top1.conf_name,
            top1.scores.tanimoto_combo,
            top1.scores.shape_tanimoto,
            top1.scores.color_tanimoto
        );
    }
    Ok(())
}

/// Deterministic LCG synthetic drug-like 3D molecule generator for repeatable workstation benchmarking.
pub(crate) fn synthesize_druglike_molecule(seed: u64, n_atoms: usize) -> Molecule {
    let mut state = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut next_f32 = || -> f32 {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0
    };

    let n = n_atoms.max(8);
    let mut atoms = Vec::with_capacity(n);
    let mut bonds = Vec::with_capacity(n);

    for k in 0..6 {
        let ang = (k as f32) * std::f32::consts::TAU / 6.0;
        let z_jit = next_f32() * 0.05;
        atoms.push(Atom::new(6, [1.4 * ang.cos(), 1.4 * ang.sin(), z_jit]));
        bonds.push(Bond {
            a: k as u32,
            b: ((k + 1) % 6) as u32,
            order: BondOrder::Aromatic,
        });
    }

    let mut cur = [1.4f32, 0.0, 0.0];
    for idx in 6..n {
        let step_dir = [next_f32(), next_f32(), next_f32() * 0.5];
        let norm =
            (step_dir[0] * step_dir[0] + step_dir[1] * step_dir[1] + step_dir[2] * step_dir[2])
                .sqrt()
                .max(1e-4);
        cur = [
            cur[0] + 1.45 * step_dir[0] / norm,
            cur[1] + 1.45 * step_dir[1] / norm,
            cur[2] + 1.45 * step_dir[2] / norm,
        ];
        let z = match idx % 7 {
            0 => 8,
            3 => 7,
            5 => 9,
            _ => 6,
        };
        let parent = if idx == 6 {
            0
        } else if idx == n / 2 {
            3
        } else {
            (idx - 1) as u32
        };
        atoms.push(Atom::new(z, cur));
        bonds.push(Bond {
            a: parent,
            b: idx as u32,
            order: if z == 8 && idx % 14 == 0 {
                BondOrder::Double
            } else {
                BondOrder::Single
            },
        });
    }

    Molecule::new(format!("SYN_{seed:07}"), atoms, bonds)
}
