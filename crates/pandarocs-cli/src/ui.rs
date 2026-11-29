//! Zero-dependency local HTTP/1.1 server for `pandarocs ui` (Apple HIG / Liquid Glass Web UI).

use anyhow::{Context, Result};
use pandarocs_core::{
    active_simd_backend, parse_mol2, parse_sdf, perceive_color_features, screen_slice, write_sdf,
    AlignConfig, ColorForceField, ConformerRep, Molecule, MultiStart, OptMode, ScoreMetric,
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

#[derive(Deserialize)]
struct ScreenRequest {
    query_text: String,
    #[serde(default = "default_sdf")]
    query_format: String,
    library_text: String,
    #[serde(default = "default_sdf")]
    library_format: String,
    #[serde(default = "default_combo")]
    opt_mode: String,
    #[serde(default = "default_starts")]
    starts: usize,
    #[serde(default = "default_metric")]
    metric: String,
    #[serde(default)]
    min_score: f32,
    #[serde(default = "default_top_k")]
    top_k: usize,
    #[serde(default)]
    optimize_top_starts: Option<usize>,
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
fn default_top_k() -> usize {
    100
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
    scores: SimilarityScores,
    mol3d: Mol3dDto,
    aligned_sdf: String,
}

#[derive(Serialize)]
struct ScreenResponse {
    query: Mol3dDto,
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

    // Map heavy atoms cleanly (keep all atoms so bonds stay valid; frontend filters H if desired)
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
        "PandaROCS Studio v{} | SIMD: {} | Threads: {}",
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

    // Read headers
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

    // Read body (cap at 64 MB for safety)
    let mut body = Vec::new();
    if content_length > 0 && content_length <= 64 * 1024 * 1024 {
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
            });
            let json = serde_json::to_vec(&payload)?;
            write_response(&mut stream, "200 OK", "application/json", &json)?;
        }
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

fn handle_screen(body: &[u8]) -> Result<ScreenResponse> {
    let req: ScreenRequest = serde_json::from_slice(body)?;
    let mut queries = parse_text(&req.query_text, &req.query_format)?;
    if queries.is_empty() {
        anyhow::bail!("Query input contains no valid 3D molecules.");
    }
    let query_mol = queries.remove(0);

    let lib_mols = parse_text(&req.library_text, &req.library_format)?;
    if lib_mols.is_empty() {
        anyhow::bail!("Library input contains no valid 3D molecules.");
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

    let scoring = ScoringParams::default();
    let q_rep = ConformerRep::from_molecule(&query_mol, &scoring)?;
    let lib_reps: Vec<ConformerRep> = lib_mols
        .par_iter()
        .filter_map(|m| ConformerRep::from_molecule(m, &scoring).ok())
        .collect();

    let cfg = ScreenConfig {
        align: AlignConfig {
            opt_mode,
            starts,
            rank_metric,
            optimize_top_starts: req.optimize_top_starts,
            scoring: scoring.clone(),
            ..AlignConfig::default()
        },
        top_k: req.top_k.clamp(1, 200),
        min_score: req.min_score.clamp(0.0, 2.0),
        best_per_mol: false,
        use_cauchy_schwarz_prefilter: true,
    };

    let report = screen_slice(&q_rep, &lib_reps, &cfg);

    let cff = &scoring.color_ff;
    let query_dto = mol_to_dto(&query_mol, cff);

    let mut hit_dtos = Vec::with_capacity(report.hits.len());
    for hit in &report.hits {
        if let Some(orig) = lib_mols.get(hit.conf_index) {
            // Perceive color features in original frame before transforming so color spheres transform identically
            let mut with_feats = orig.clone();
            with_feats.color_features = perceive_color_features(orig, cff);
            let mut aligned =
                with_feats.transformed(hit.transform.rotation_matrix(), hit.transform.trans);
            aligned
                .properties
                .insert("PandaROCS_Query".into(), query_mol.name.clone());
            aligned.properties.insert(
                "PandaROCS_TanimotoCombo".into(),
                format!("{:.4}", hit.scores.tanimoto_combo),
            );
            aligned.properties.insert(
                "PandaROCS_ShapeTanimoto".into(),
                format!("{:.4}", hit.scores.shape_tanimoto),
            );
            aligned.properties.insert(
                "PandaROCS_ColorTanimoto".into(),
                format!("{:.4}", hit.scores.color_tanimoto),
            );

            let mut sdf_buf = Vec::new();
            let _ = write_sdf(&mut sdf_buf, std::slice::from_ref(&aligned));
            let aligned_sdf = String::from_utf8(sdf_buf).unwrap_or_default();

            hit_dtos.push(HitDto {
                rank: hit.rank,
                name: hit.conf_name.clone(),
                mol_name: hit.mol_name.clone(),
                scores: hit.scores,
                mol3d: mol_to_dto(&aligned, cff),
                aligned_sdf,
            });
        }
    }

    Ok(ScreenResponse {
        query: query_dto,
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
    };

    let report = screen_slice(&query_rep, &library, &cfg);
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
