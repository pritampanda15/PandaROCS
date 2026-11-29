//! Zero-dependency local HTTP/1.1 server for `pandarocs ui` (Apple HIG / Liquid Glass Web Studio).
//! Supports SDF/MOL2 uploads, direct local `.prodb` screening with 3D hit reconstruction,
//! receptor PDB/mmCIF exclusion volumes, multi-query consensus, and custom color feature weights.

use anyhow::{Context, Result};
use pandarocs_core::{
    active_simd_backend, parse_mol2, parse_sdf, perceive_color_features, screen_prodb_multi,
    screen_slice_multi, write_sdf, AlignConfig, CanonicalExclusion, ColorForceField, ConformerRep,
    ConsensusMode, ExclusionVolume, Molecule, MultiStart, OptMode, ProdbStore, ScoreMetric,
    ScoringParams, ScreenConfig, SimilarityScores,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Instant;

use crate::synthesize_druglike_molecule;

const INDEX_HTML: &str = include_str!("../assets/index.html");
const DEFAULT_QUERY_SDF: &str = include_str!("../../../examples/data/ibuprofen_query.sdf");
const DEFAULT_PANEL_SDF: &str = include_str!("../../../examples/data/nsaid_panel.sdf");
const DEFAULT_POCKET_PDB: &str = include_str!("../../../examples/data/cox2_pocket_demo.pdb");

#[derive(Deserialize)]
struct ScreenRequest {
    query_text: String,
    #[serde(default = "default_sdf")]
    query_format: String,
    #[serde(default)]
    library_text: String,
    #[serde(default = "default_sdf")]
    library_format: String,
    #[serde(default)]
    prodb_path: Option<String>,
    #[serde(default)]
    receptor_text: Option<String>,
    #[serde(default)]
    receptor_format: Option<String>,
    #[serde(default = "default_pocket_cutoff")]
    pocket_cutoff: f32,
    #[serde(default = "default_clash_weight")]
    clash_weight: f32,
    #[serde(default = "default_combo")]
    opt_mode: String,
    #[serde(default = "default_starts")]
    starts: usize,
    #[serde(default = "default_metric")]
    metric: String,
    #[serde(default = "default_consensus")]
    consensus: String,
    #[serde(default)]
    min_score: f32,
    #[serde(default = "default_top_k")]
    top_k: usize,
    #[serde(default)]
    best_per_mol: bool,
    #[serde(default)]
    optimize_top_starts: Option<usize>,
    /// Optional 6 custom Mills-Dean feature weights: [Donor, Acceptor, Cation, Anion, Hydrophobe, Ring].
    #[serde(default)]
    color_weights: Option<[f32; 6]>,
}

fn default_sdf() -> String {
    "sdf".to_string()
}
fn default_combo() -> String {
    "combo".to_string()
}
fn default_starts() -> usize {
    4
}
fn default_metric() -> String {
    "tanimoto_combo".to_string()
}
fn default_consensus() -> String {
    "max".to_string()
}
fn default_top_k() -> usize {
    100
}
fn default_pocket_cutoff() -> f32 {
    6.0
}
fn default_clash_weight() -> f32 {
    0.5
}

#[derive(Deserialize)]
struct ProdbInfoRequest {
    path: String,
}

#[derive(Deserialize)]
struct BenchRequest {
    #[serde(default = "default_bench_confs")]
    conformers: usize,
    #[serde(default = "default_bench_atoms")]
    atoms: usize,
    #[serde(default = "default_combo")]
    opt_mode: String,
    #[serde(default)]
    optimize_top_starts: Option<usize>,
}

fn default_bench_confs() -> usize {
    50_000
}
fn default_bench_atoms() -> usize {
    22
}

#[derive(Serialize)]
struct AtomDto {
    z: u8,
    x: f32,
    y: f32,
    z_coord: f32,
}

#[derive(Serialize)]
struct BondDto {
    a: u32,
    b: u32,
    order: u8,
}

#[derive(Serialize)]
struct ColorDto {
    kind: &'static str,
    x: f32,
    y: f32,
    z: f32,
    radius: f32,
}

#[derive(Serialize)]
struct ExclusionDto {
    x: f32,
    y: f32,
    z: f32,
    radius: f32,
}

#[derive(Serialize)]
struct Mol3dDto {
    name: String,
    heavy_atoms: usize,
    atoms: Vec<AtomDto>,
    bonds: Vec<BondDto>,
    colors: Vec<ColorDto>,
}

#[derive(Serialize)]
struct HitDto {
    rank: usize,
    name: String,
    mol_name: String,
    query_name: String,
    best_query_index: usize,
    scores: SimilarityScores,
    mol3d: Mol3dDto,
    aligned_sdf: String,
}

#[derive(Serialize)]
struct ScreenResponse {
    queries: Vec<Mol3dDto>,
    exclusion_spheres: Vec<ExclusionDto>,
    hits: Vec<HitDto>,
    total_conformers: u64,
    evaluated: u64,
    pruned: u64,
    elapsed_ms: f64,
    conformers_per_sec: f64,
    simd_backend: &'static str,
    threads: usize,
}

fn mol_to_dto(mol: &Molecule, cff: &ColorForceField) -> Mol3dDto {
    let feats = if mol.color_features.is_empty() {
        perceive_color_features(mol, cff)
    } else {
        mol.color_features.clone()
    };

    let atoms = mol
        .atoms
        .iter()
        .map(|a| AtomDto {
            z: a.atomic_num,
            x: a.coords[0],
            y: a.coords[1],
            z_coord: a.coords[2],
        })
        .collect();

    let bonds = mol
        .bonds
        .iter()
        .map(|b| BondDto {
            a: b.a,
            b: b.b,
            order: b.order.to_sdf_code(),
        })
        .collect();

    let colors = feats
        .iter()
        .map(|f| ColorDto {
            kind: f.color_type.name(),
            x: f.coords[0],
            y: f.coords[1],
            z: f.coords[2],
            radius: f.radius,
        })
        .collect();

    Mol3dDto {
        name: mol.name.clone(),
        heavy_atoms: mol.heavy_atom_count(),
        atoms,
        bonds,
        colors,
    }
}

fn parse_text(text: &str, format: &str) -> Result<Vec<Molecule>> {
    let fmt = format.to_ascii_lowercase();
    if fmt == "mol2" || text.contains("@<TRIPOS>MOLECULE") {
        Ok(parse_mol2(text)?)
    } else {
        Ok(parse_sdf(text)?)
    }
}

pub fn run_ui_server(host: &str, port: u16, open_browser: bool) -> Result<()> {
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr)
        .with_context(|| format!("failed to bind PandaROCS UI server on http://{addr}"))?;

    let url = format!("http://{addr}");
    eprintln!(
        "PandaROCS Studio v{} (Academic & Non-Commercial Research Only) | SIMD: {} | Threads: {}",
        env!("CARGO_PKG_VERSION"),
        active_simd_backend(),
        rayon::current_num_threads()
    );
    eprintln!("Serving Apple HIG Web Studio at {url}");
    eprintln!("Press Ctrl+C to stop.");

    if open_browser {
        #[cfg(target_os = "macos")]
        let _ = std::process::Command::new("open").arg(&url).spawn();
        #[cfg(target_os = "linux")]
        let _ = std::process::Command::new("xdg-open").arg(&url).spawn();
    }

    let listener = Arc::new(listener);
    for stream in listener.incoming() {
        match stream {
            Ok(stream) => {
                std::thread::spawn(move || {
                    if let Err(err) = handle_connection(stream) {
                        eprintln!("UI request error: {err}");
                    }
                });
            }
            Err(e) => eprintln!("Accept error: {e}"),
        }
    }
    Ok(())
}

fn handle_connection(mut stream: TcpStream) -> Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(());
    }

    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Ok(());
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_length = 0usize;
    loop {
        let mut h = String::new();
        let n = reader.read_line(&mut h)?;
        if n == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body = Vec::new();
    if content_length > 0 && content_length <= 128 * 1024 * 1024 {
        body.resize(content_length, 0);
        reader.read_exact(&mut body)?;
    }

    match (method, path) {
        ("GET", "/") | ("GET", "/index.html") => {
            write_response(
                &mut stream,
                "200 OK",
                "text/html; charset=utf-8",
                INDEX_HTML.as_bytes(),
            )?;
        }
        ("GET", "/api/status") => {
            let payload = serde_json::json!({
                "version": env!("CARGO_PKG_VERSION"),
                "simd_backend": active_simd_backend(),
                "threads": rayon::current_num_threads(),
                "default_query_sdf": DEFAULT_QUERY_SDF,
                "default_library_sdf": DEFAULT_PANEL_SDF,
                "default_pocket_pdb": DEFAULT_POCKET_PDB,
                "default_color_weights": ColorForceField::implicit_mills_dean().weights,
            });
            let json = serde_json::to_vec(&payload)?;
            write_response(&mut stream, "200 OK", "application/json", &json)?;
        }
        ("POST", "/api/prodb_info") => match handle_prodb_info(&body) {
            Ok(val) => {
                let json = serde_json::to_vec(&val)?;
                write_response(&mut stream, "200 OK", "application/json", &json)?;
            }
            Err(e) => {
                let err_json = serde_json::to_vec(&serde_json::json!({ "error": e.to_string() }))?;
                write_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json",
                    &err_json,
                )?;
            }
        },
        ("POST", "/api/screen") => match handle_screen(&body) {
            Ok(resp) => {
                let json = serde_json::to_vec(&resp)?;
                write_response(&mut stream, "200 OK", "application/json", &json)?;
            }
            Err(e) => {
                let err_json = serde_json::to_vec(&serde_json::json!({ "error": e.to_string() }))?;
                write_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json",
                    &err_json,
                )?;
            }
        },
        ("POST", "/api/bench") => match handle_bench(&body) {
            Ok(val) => {
                let json = serde_json::to_vec(&val)?;
                write_response(&mut stream, "200 OK", "application/json", &json)?;
            }
            Err(e) => {
                let err_json = serde_json::to_vec(&serde_json::json!({ "error": e.to_string() }))?;
                write_response(
                    &mut stream,
                    "400 Bad Request",
                    "application/json",
                    &err_json,
                )?;
            }
        },
        ("OPTIONS", _) => {
            write_response(&mut stream, "204 No Content", "text/plain", b"")?;
        }
        _ => {
            write_response(
                &mut stream,
                "404 Not Found",
                "application/json",
                br#"{"error":"not found"}"#,
            )?;
        }
    }

    Ok(())
}

fn write_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         Connection: close\r\n\r\n",
        body.len()
    )?;
    stream.write_all(body)?;
    stream.flush()?;
    Ok(())
}

fn handle_prodb_info(body: &[u8]) -> Result<serde_json::Value> {
    let req: ProdbInfoRequest = serde_json::from_slice(body)?;
    let store = ProdbStore::open(req.path.trim())
        .with_context(|| format!("could not open .prodb database at '{}'", req.path.trim()))?;
    let st = store.stats();
    Ok(serde_json::to_value(st)?)
}

fn handle_screen(body: &[u8]) -> Result<ScreenResponse> {
    let req: ScreenRequest = serde_json::from_slice(body)?;
    let query_mols = parse_text(&req.query_text, &req.query_format)?;
    if query_mols.is_empty() {
        anyhow::bail!("Query input contains no valid 3D molecules.");
    }

    let opt_mode = if req.opt_mode.eq_ignore_ascii_case("shape") {
        OptMode::Shape
    } else {
        OptMode::Combo
    };

    let starts = if req.starts >= 10 {
        MultiStart::Ten
    } else {
        MultiStart::Four
    };

    let rank_metric = match req.metric.to_ascii_lowercase().as_str() {
        "shape_tanimoto" => ScoreMetric::ShapeTanimoto,
        "color_tanimoto" => ScoreMetric::ColorTanimoto,
        "ref_tversky_combo" => ScoreMetric::RefTverskyCombo,
        "fit_tversky_combo" => ScoreMetric::FitTverskyCombo,
        _ => ScoreMetric::TanimotoCombo,
    };

    let consensus = match req.consensus.to_ascii_lowercase().as_str() {
        "mean" => ConsensusMode::Mean,
        "rrf" | "reciprocal_rank" => ConsensusMode::ReciprocalRank,
        _ => ConsensusMode::Max,
    };

    let mut cff = ColorForceField::implicit_mills_dean();
    if let Some(weights) = req.color_weights {
        for (dst, src) in cff.weights.iter_mut().zip(weights.iter()) {
            *dst = src.clamp(0.0, 3.0);
        }
    }

    let mut scoring = ScoringParams {
        color_ff: cff.clone(),
        ..ScoringParams::default()
    };

    let has_receptor = req
        .receptor_text
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty());

    let mut cfg = ScreenConfig {
        align: AlignConfig {
            opt_mode,
            starts,
            rank_metric,
            optimize_top_starts: req.optimize_top_starts,
            clash_weight: if has_receptor {
                req.clash_weight.clamp(0.0, 3.0)
            } else {
                0.0
            },
            scoring: scoring.clone(),
            ..AlignConfig::default()
        },
        top_k: req.top_k.clamp(1, 200),
        min_score: req.min_score.clamp(0.0, 2.0),
        best_per_mol: req.best_per_mol,
        use_cauchy_schwarz_prefilter: true,
        consensus,
    };

    let build_exclusions =
        |q_reps: &[ConformerRep]| -> (Option<Vec<Option<CanonicalExclusion>>>, Vec<ExclusionDto>) {
            if let Some(rec_txt) = req
                .receptor_text
                .as_deref()
                .filter(|s| !s.trim().is_empty())
            {
                let fmt = req.receptor_format.as_deref().unwrap_or("pdb");
                let mut excls = Vec::with_capacity(query_mols.len());
                let mut visual_spheres = Vec::new();
                for (qi, (qm, qr)) in query_mols.iter().zip(q_reps.iter()).enumerate() {
                    let ev = ExclusionVolume::from_text(rec_txt, fmt, qm, req.pocket_cutoff);
                    if qi == 0 {
                        // Cap visual spheres at 120 closest pocket atoms for smooth 60fps canvas rendering
                        for s in ev.spheres.iter().take(120) {
                            visual_spheres.push(ExclusionDto {
                                x: s.coords[0],
                                y: s.coords[1],
                                z: s.coords[2],
                                radius: s.radius,
                            });
                        }
                    }
                    excls.push(if ev.is_empty() {
                        None
                    } else {
                        Some(ev.to_canonical(&qr.orig_to_canonical))
                    });
                }
                (Some(excls), visual_spheres)
            } else {
                (None, Vec::new())
            }
        };

    let query_dtos: Vec<Mol3dDto> = query_mols.iter().map(|q| mol_to_dto(q, &cff)).collect();

    // Branch A: Local memory-mapped .prodb screening (supports millions of conformers!)
    if let Some(prodb_path) = req.prodb_path.as_deref().filter(|s| !s.trim().is_empty()) {
        let store = ProdbStore::open(prodb_path.trim())
            .with_context(|| format!("failed to open .prodb '{}'", prodb_path.trim()))?;
        let st = store.stats();
        scoring.radii_mode = st.radii_mode;
        scoring.gaussian_p = st.gaussian_p;
        cfg.align.scoring = scoring.clone();

        let q_reps: Vec<ConformerRep> = query_mols
            .iter()
            .map(|q| ConformerRep::from_molecule(q, &scoring))
            .collect::<pandarocs_core::Result<Vec<_>>>()?;
        let (excls, exclusion_spheres) = build_exclusions(&q_reps);

        let report = screen_prodb_multi(&q_reps, excls.as_deref(), &store, &cfg);

        let mut hit_dtos = Vec::with_capacity(report.hits.len());
        for hit in &report.hits {
            let mut aligned =
                store.reconstruct_aligned_molecule(hit.conf_index, &hit.transform, &cff);
            attach_sdf_props(&mut aligned, hit);
            let mut sdf_buf = Vec::new();
            let _ = write_sdf(&mut sdf_buf, std::slice::from_ref(&aligned));
            let aligned_sdf = String::from_utf8(sdf_buf).unwrap_or_default();

            hit_dtos.push(HitDto {
                rank: hit.rank,
                name: hit.conf_name.clone(),
                mol_name: hit.mol_name.clone(),
                query_name: hit.query_name.clone(),
                best_query_index: hit.best_query_index,
                scores: hit.scores,
                mol3d: mol_to_dto(&aligned, &cff),
                aligned_sdf,
            });
        }

        return Ok(ScreenResponse {
            queries: query_dtos,
            exclusion_spheres,
            hits: hit_dtos,
            total_conformers: report.total_conformers,
            evaluated: report.conformers_evaluated,
            pruned: report.conformers_pruned,
            elapsed_ms: report.elapsed_secs * 1000.0,
            conformers_per_sec: report.conformers_per_sec,
            simd_backend: active_simd_backend(),
            threads: rayon::current_num_threads(),
        });
    }

    // Branch B: Uploaded SDF / MOL2 library
    let lib_mols = parse_text(&req.library_text, &req.library_format)?;
    if lib_mols.is_empty() {
        anyhow::bail!("Library input contains no valid 3D molecules.");
    }

    let q_reps: Vec<ConformerRep> = query_mols
        .iter()
        .map(|q| ConformerRep::from_molecule(q, &scoring))
        .collect::<pandarocs_core::Result<Vec<_>>>()?;
    let (excls, exclusion_spheres) = build_exclusions(&q_reps);

    let lib_reps: Vec<ConformerRep> = lib_mols
        .par_iter()
        .filter_map(|m| ConformerRep::from_molecule(m, &scoring).ok())
        .collect();

    let report = screen_slice_multi(&q_reps, excls.as_deref(), &lib_reps, &cfg);

    let mut hit_dtos = Vec::with_capacity(report.hits.len());
    for hit in &report.hits {
        if let Some(orig) = lib_mols.get(hit.conf_index) {
            let mut with_feats = orig.clone();
            with_feats.color_features = perceive_color_features(orig, &cff);
            let mut aligned =
                with_feats.transformed(hit.transform.rotation_matrix(), hit.transform.trans);
            attach_sdf_props(&mut aligned, hit);

            let mut sdf_buf = Vec::new();
            let _ = write_sdf(&mut sdf_buf, std::slice::from_ref(&aligned));
            let aligned_sdf = String::from_utf8(sdf_buf).unwrap_or_default();

            hit_dtos.push(HitDto {
                rank: hit.rank,
                name: hit.conf_name.clone(),
                mol_name: hit.mol_name.clone(),
                query_name: hit.query_name.clone(),
                best_query_index: hit.best_query_index,
                scores: hit.scores,
                mol3d: mol_to_dto(&aligned, &cff),
                aligned_sdf,
            });
        }
    }

    Ok(ScreenResponse {
        queries: query_dtos,
        exclusion_spheres,
        hits: hit_dtos,
        total_conformers: report.total_conformers,
        evaluated: report.conformers_evaluated,
        pruned: report.conformers_pruned,
        elapsed_ms: report.elapsed_secs * 1000.0,
        conformers_per_sec: report.conformers_per_sec,
        simd_backend: active_simd_backend(),
        threads: rayon::current_num_threads(),
    })
}

fn attach_sdf_props(mol: &mut Molecule, hit: &pandarocs_core::ScreenHit) {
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

fn handle_bench(body: &[u8]) -> Result<serde_json::Value> {
    let req: BenchRequest = serde_json::from_slice(body)?;
    let n = req.conformers.clamp(1_000, 200_000);
    let atoms = req.atoms.clamp(10, 40);
    let opt_mode = if req.opt_mode.eq_ignore_ascii_case("shape") {
        OptMode::Shape
    } else {
        OptMode::Combo
    };

    let params = ScoringParams::default();
    let query_mol = synthesize_druglike_molecule(0, atoms);
    let query_rep = ConformerRep::from_molecule(&query_mol, &params)?;

    let t_gen = Instant::now();
    let library: Vec<ConformerRep> = (0..n)
        .into_par_iter()
        .map(|i| {
            let m = synthesize_druglike_molecule(i as u64 + 1, atoms);
            ConformerRep::from_molecule(&m, &params).unwrap()
        })
        .collect();
    let gen_secs = t_gen.elapsed().as_secs_f64();

    let cfg = ScreenConfig {
        align: AlignConfig {
            opt_mode,
            starts: MultiStart::Four,
            optimize_top_starts: req.optimize_top_starts,
            scoring: params,
            ..AlignConfig::default()
        },
        top_k: 10,
        min_score: 0.0,
        best_per_mol: false,
        use_cauchy_schwarz_prefilter: false,
        consensus: ConsensusMode::Max,
    };

    let report = pandarocs_core::screen_slice(&query_rep, &library, &cfg);
    Ok(serde_json::json!({
        "mode": format!("{opt_mode:?}"),
        "conformers": report.total_conformers,
        "atoms": atoms,
        "gen_secs": gen_secs,
        "elapsed_secs": report.elapsed_secs,
        "conformers_per_sec": report.conformers_per_sec,
        "est_1m_secs": 1_000_000.0 / report.conformers_per_sec.max(1.0),
        "simd_backend": active_simd_backend(),
        "threads": rayon::current_num_threads(),
    }))
}
