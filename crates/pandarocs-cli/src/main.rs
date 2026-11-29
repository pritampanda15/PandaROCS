mod ui;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use pandarocs_core::{
    active_simd_backend, align_molecules, read_molecules_file, screen_prodb, screen_slice,
    write_sdf_file, AlignConfig, Atom, Bond, BondOrder, ColorForceField, ConformerRep, Molecule,
    MultiStart, OptMode, ProdbBuilder, ProdbStore, RadiiMode, ScoreMetric, ScoringParams,
    ScreenConfig,
};
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser)]
#[command(
    name = "pandarocs",
    version,
    about = "PandaROCS — High-Performance 3D Gaussian Shape & Pharmacophore ('Color') Virtual Screener",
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

#[derive(Subcommand)]
enum Commands {
    /// Index SDF/MOL2 conformer files into a memory-mapped .prodb binary store.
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

        /// Optional custom color force field JSON file.
        #[arg(long)]
        color_ff: Option<PathBuf>,
    },

    /// Screen one or more query conformers against a .prodb database or SDF/MOL2 library.
    Screen {
        /// Query molecule file (.sdf, .sdf.gz, .mol2, .mol2.gz).
        #[arg(short, long)]
        query: PathBuf,

        /// Target database (.prodb) or molecular file (.sdf/.mol2/.gz).
        #[arg(short = 'd', long)]
        database: PathBuf,

        /// Output TSV hits table (prints to stdout if omitted).
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Optional aligned 3D poses output (.sdf) when screening an SDF/MOL2 library.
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
    },

    /// Launch the interactive Apple HIG / Liquid Glass 3D screening web studio.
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
            color_ff,
        } => {
            let t0 = Instant::now();
            let cff = load_color_ff(&color_ff)?;
            let params = ScoringParams {
                radii_mode: radii.into(),
                color_ff: cff,
                ..ScoringParams::default()
            };

            let mut builder = ProdbBuilder::new(params);
            let mut total_added = 0usize;
            let mut total_skipped = 0usize;

            for path in &input {
                let mols = read_molecules_file(path)
                    .with_context(|| format!("failed to parse {}", path.display()))?;
                let (added, skipped) = builder.push_molecules_parallel(&mols);
                total_added += added;
                total_skipped += skipped;
            }

            let stats = builder
                .write_to_file(&output)
                .with_context(|| format!("failed writing {}", output.display()))?;

            let elapsed = t0.elapsed().as_secs_f64();
            eprintln!(
                "Indexed {} conformers ({} molecules, {} skipped) -> {} ({:.2} MB) in {:.2}s ({:.0} conf/s)",
                total_added,
                stats.num_molecules,
                total_skipped,
                output.display(),
                stats.file_size_bytes as f64 / (1024.0 * 1024.0),
                elapsed,
                total_added as f64 / elapsed.max(1e-6),
            );
            Ok(())
        }

        Commands::Screen {
            query,
            database,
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
                color_ff: cff,
                ..ScoringParams::default()
            };

            let align_cfg = AlignConfig {
                opt_mode: opt_mode.into(),
                starts: parse_starts(starts)?,
                rank_metric: metric.into(),
                optimize_top_starts,
                scoring: scoring.clone(),
                ..AlignConfig::default()
            };

            let screen_cfg = ScreenConfig {
                align: align_cfg,
                top_k: top,
                min_score,
                best_per_mol: !all_conformers,
                use_cauchy_schwarz_prefilter: true,
            };

            eprintln!(
                "PandaROCS v{} | SIMD: {} | Threads: {}",
                env!("CARGO_PKG_VERSION"),
                active_simd_backend(),
                rayon::current_num_threads()
            );

            let (report, source_mols): (_, Option<Vec<Molecule>>) = if db_ext == "prodb" {
                let store = ProdbStore::open(&database)
                    .with_context(|| format!("failed opening {}", database.display()))?;
                let st = store.stats();
                scoring.radii_mode = st.radii_mode;
                scoring.gaussian_p = st.gaussian_p;

                let q_rep = ConformerRep::from_molecule(&queries[0], &scoring)?;
                let mut cfg = screen_cfg;
                cfg.align.scoring = scoring;
                (screen_prodb(&q_rep, &store, &cfg), None)
            } else {
                let q_rep = ConformerRep::from_molecule(&queries[0], &scoring)?;
                let lib_mols = read_molecules_file(&database)
                    .with_context(|| format!("failed reading library {}", database.display()))?;
                let lib_reps: Vec<ConformerRep> = lib_mols
                    .par_iter()
                    .filter_map(|m| ConformerRep::from_molecule(m, &scoring).ok())
                    .collect();
                (screen_slice(&q_rep, &lib_reps, &screen_cfg), Some(lib_mols))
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
                "Rank\tName\tMolecule\tQuery\tTanimotoCombo\tShapeTanimoto\tColorTanimoto\tRefTverskyCombo\tFitTverskyCombo"
            )?;
            for hit in &report.hits {
                writeln!(
                    out,
                    "{}\t{}\t{}\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}",
                    hit.rank,
                    hit.conf_name,
                    hit.mol_name,
                    hit.query_name,
                    hit.scores.tanimoto_combo,
                    hit.scores.shape_tanimoto,
                    hit.scores.color_tanimoto,
                    hit.scores.ref_tversky_combo,
                    hit.scores.fit_tversky_combo,
                )?;
            }
            out.flush()?;

            if let Some(sdf_path) = aligned_sdf {
                if let Some(mols) = source_mols {
                    let mut aligned_out = Vec::with_capacity(report.hits.len());
                    for hit in &report.hits {
                        if let Some(m) = mols.get(hit.conf_index) {
                            let mut tr =
                                m.transformed(hit.transform.rotation_matrix(), hit.transform.trans);
                            tr.properties
                                .insert("PandaROCS_Query".into(), hit.query_name.clone());
                            tr.properties.insert(
                                "PandaROCS_TanimotoCombo".into(),
                                format!("{:.4}", hit.scores.tanimoto_combo),
                            );
                            tr.properties.insert(
                                "PandaROCS_ShapeTanimoto".into(),
                                format!("{:.4}", hit.scores.shape_tanimoto),
                            );
                            tr.properties.insert(
                                "PandaROCS_ColorTanimoto".into(),
                                format!("{:.4}", hit.scores.color_tanimoto),
                            );
                            aligned_out.push(tr);
                        }
                    }
                    write_sdf_file(&sdf_path, &aligned_out)?;
                    eprintln!(
                        "Wrote {} aligned 3D poses to {}",
                        aligned_out.len(),
                        sdf_path.display()
                    );
                } else {
                    eprintln!(
                        "Note: --aligned-sdf requires an SDF/MOL2 input library (raw .prodb stores only heavy-atom Gaussians)."
                    );
                }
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
        } => run_builtin_benchmark(conformers, atoms, opt_mode.into(), optimize_top_starts),

        Commands::Ui {
            host,
            port,
            no_open,
        } => ui::run_ui_server(&host, port, !no_open),
    }
}

fn run_builtin_benchmark(
    num_conformers: usize,
    num_atoms: usize,
    opt_mode: OptMode,
    optimize_top_starts: Option<usize>,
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
    };

    let report = screen_slice(&query_rep, &library, &cfg);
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

    // 6-membered aromatic core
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

    // Attach realistic polar & hydrophobic substituents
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
            0 => 8, // O
            3 => 7, // N
            5 => 9, // F
            _ => 6, // C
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
