//! Zero-dependency local HTTP/1.1 server for `pandarocs ui` (Apple HIG / Liquid Glass Web Studio).
//! Supports SDF/MOL2 uploads, direct local `.prodb` screening with 3D hit reconstruction,
//! receptor PDB/mmCIF exclusion volumes, multi-query consensus, and custom color feature weights.

use anyhow::{Context, Result};
use pandarocs_core::{
    active_simd_backend, element::covalent_radius, parse_mol2, parse_sdf, perceive_color_features,
    screen_prodb_multi, screen_slice_multi, write_sdf, AlignConfig, CanonicalExclusion,
    ColorForceField, ConformerRep, ConsensusMode, ExclusionVolume, Molecule, MultiStart, OptMode,
    PotencyPrediction, ProdbStore, QsarCvMetrics, QsarModel, ScoreMetric, ScoringParams,
    ScreenConfig, SimilarityScores,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Instant;

use crate::synthesize_druglike_molecule;

const INDEX_HTML: &str = include_str!("../assets/index.html");
const DEFAULT_QUERY_SDF: &str = include_str!("../../../examples/data/ibuprofen_query.sdf");
const DEFAULT_PANEL_SDF: &str = include_str!("../../../examples/data/nsaid_panel.sdf");
const DEFAULT_POCKET_PDB: &str = include_str!("../../../examples/data/cox2_pocket_demo.pdb");
const DEFAULT_SAR_SDF: &str = include_str!("../../../examples/data/cox2_sar_train.sdf");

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
    /// Optional per-sphere relative multipliers for the primary Query ligand's pharmacophores (e.g., 0.0=Muted, 1.0=Normal, 2.5=Required).
    #[serde(default)]
    query_feature_scales: Option<Vec<f32>>,
    /// Optional labeled training SDF carrying experimental pIC50 / IC50_nM tags for 3D-ROCS GP potency prediction.
    #[serde(default)]
    sar_train_text: Option<String>,
    #[serde(default)]
    sar_tag: Option<String>,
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
    #[serde(default)]
    use_gpu: bool,
}

fn detected_gpu_label() -> Option<&'static str> {
    static GPU_LABEL: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    GPU_LABEL
        .get_or_init(|| {
            #[cfg(feature = "gpu")]
            {
                pandarocs_core::probe_gpu_device()
                    .map(|info| format!("{} ({})", info.name, info.backend))
            }
            #[cfg(not(feature = "gpu"))]
            {
                None
            }
        })
        .as_deref()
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
    weight_scale: f32,
}

#[derive(Serialize)]
struct PocketAtomDto {
    z: u8,
    name: String,
    x: f32,
    y: f32,
    z_coord: f32,
}

#[derive(Serialize)]
struct PocketResidueDto {
    label: String,
    res_name: String,
    chain_id: String,
    res_seq: i32,
    kind: &'static str,
    centroid: [f32; 3],
    atoms: Vec<PocketAtomDto>,
    bonds: Vec<(u16, u16)>,
}

#[derive(Serialize)]
struct ResidueContactDto {
    label: String,
    res_kind: &'static str,
    interaction: &'static str,
    dist: f32,
    lig_pos: [f32; 3],
    res_pos: [f32; 3],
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
struct MolPropsDto {
    mw: f32,
    formula: String,
    heavy_atoms: usize,
    hbd: usize,
    hba: usize,
    rings: usize,
    ro5_pass: bool,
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
    props: MolPropsDto,
    aligned_sdf: String,
    residue_contacts: Vec<ResidueContactDto>,
    potency: Option<PotencyPrediction>,
}

#[derive(Serialize)]
struct ScreenResponse {
    queries: Vec<Mol3dDto>,
    pocket_residues: Vec<PocketResidueDto>,
    qsar_cv: Option<QsarCvMetrics>,
    hits: Vec<HitDto>,
    total_conformers: u64,
    evaluated: u64,
    pruned: u64,
    elapsed_ms: f64,
    conformers_per_sec: f64,
    simd_backend: &'static str,
    threads: usize,
}

fn atomic_weight(z: u8) -> f32 {
    match z {
        1 => 1.008,
        5 => 10.81,
        6 => 12.011,
        7 => 14.007,
        8 => 15.999,
        9 => 18.998,
        14 => 28.085,
        15 => 30.974,
        16 => 32.06,
        17 => 35.45,
        35 => 79.904,
        53 => 126.904,
        _ => 12.011,
    }
}

fn compute_mol_props(mol: &Molecule) -> MolPropsDto {
    let n = mol.atoms.len();
    let has_explicit_h = mol.atoms.iter().any(|a| a.atomic_num == 1);
    let mut bond_order_sum = vec![0.0f32; n];
    let mut explicit_h_neighbors = vec![0usize; n];
    for b in &mol.bonds {
        let a = b.a as usize;
        let c = b.b as usize;
        if a >= n || c >= n {
            continue;
        }
        let ord = match b.order {
            pandarocs_core::BondOrder::Single => 1.0,
            pandarocs_core::BondOrder::Double => 2.0,
            pandarocs_core::BondOrder::Triple => 3.0,
            pandarocs_core::BondOrder::Aromatic => 1.5,
        };
        bond_order_sum[a] += ord;
        bond_order_sum[c] += ord;
        if mol.atoms[c].atomic_num == 1 {
            explicit_h_neighbors[a] += 1;
        }
        if mol.atoms[a].atomic_num == 1 {
            explicit_h_neighbors[c] += 1;
        }
    }

    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    let mut mw = 0.0f32;
    let mut heavy_atoms = 0usize;
    let mut hbd = 0usize;
    let mut hba = 0usize;

    for (i, atom) in mol.atoms.iter().enumerate() {
        let z = atom.atomic_num;
        mw += atomic_weight(z);
        let sym = pandarocs_core::element::symbol_from_atomic_number(z);
        *counts.entry(sym).or_insert(0) += 1;
        if z > 1 {
            heavy_atoms += 1;
            let implicit_h = if has_explicit_h {
                0usize
            } else {
                let target_val = match z {
                    6 => 4.0,
                    7 => 3.0,
                    8 => 2.0,
                    15 => 3.0,
                    16 => 2.0,
                    9 | 17 | 35 | 53 => 1.0,
                    _ => 0.0,
                };
                let adj = target_val + (atom.formal_charge as f32) - bond_order_sum[i];
                if adj > 0.25 {
                    adj.round() as usize
                } else {
                    0
                }
            };
            if implicit_h > 0 {
                mw += (implicit_h as f32) * 1.008;
                *counts.entry("H").or_insert(0) += implicit_h;
            }
            if z == 7 || z == 8 {
                hba += 1;
                if explicit_h_neighbors[i] + implicit_h > 0 {
                    hbd += 1;
                }
            }
        }
    }

    // Hill system molecular formula (C, H, then alphabetical)
    let mut formula = String::new();
    for key in ["C", "H"] {
        if let Some(&cnt) = counts.get(key) {
            formula.push_str(key);
            if cnt > 1 {
                formula.push_str(&cnt.to_string());
            }
        }
    }
    for (sym, cnt) in &counts {
        if *sym == "C" || *sym == "H" {
            continue;
        }
        formula.push_str(sym);
        if *cnt > 1 {
            formula.push_str(&cnt.to_string());
        }
    }

    // Count rings via perceived aromatic/aliphatic ring features, falling back to cyclomatic number E - V + C
    let feat_rings = mol
        .color_features
        .iter()
        .filter(|f| f.color_type == pandarocs_core::ColorType::Ring)
        .count();
    let rings = if feat_rings > 0 {
        feat_rings
    } else {
        let heavy_edges = mol
            .bonds
            .iter()
            .filter(|b| {
                mol.atoms
                    .get(b.a as usize)
                    .is_some_and(|a| a.atomic_num > 1)
                    && mol
                        .atoms
                        .get(b.b as usize)
                        .is_some_and(|a| a.atomic_num > 1)
            })
            .count();
        heavy_edges.saturating_add(1).saturating_sub(heavy_atoms)
    };

    let ro5_pass = mw <= 500.0 && hbd <= 5 && hba <= 10;

    MolPropsDto {
        mw,
        formula,
        heavy_atoms,
        hbd,
        hba,
        rings,
        ro5_pass,
    }
}

fn residue_chem_kind(res_name: &str) -> &'static str {
    match res_name.to_ascii_uppercase().as_str() {
        "ARG" | "LYS" | "HIS" | "HIP" | "HID" | "HIE" => "basic",
        "ASP" | "GLU" => "acidic",
        "SER" | "THR" | "ASN" | "GLN" | "TYR" | "CYS" => "polar",
        _ => "hydrophobic",
    }
}

fn build_pocket_residues(ev: &ExclusionVolume) -> Vec<PocketResidueDto> {
    let mut grouped: BTreeMap<(String, i32, String), Vec<&pandarocs_core::ExclusionSphere>> =
        BTreeMap::new();
    for s in &ev.spheres {
        grouped
            .entry((s.chain_id.clone(), s.res_seq, s.res_name.clone()))
            .or_default()
            .push(s);
    }

    let mut out = Vec::with_capacity(grouped.len());
    for ((chain_id, res_seq, res_name), atoms_ref) in grouped {
        let label = atoms_ref[0].residue_label();
        let kind = residue_chem_kind(&res_name);

        let mut cx = 0.0f32;
        let mut cy = 0.0f32;
        let mut cz = 0.0f32;
        let mut atoms = Vec::with_capacity(atoms_ref.len());
        for a in &atoms_ref {
            cx += a.coords[0];
            cy += a.coords[1];
            cz += a.coords[2];
            atoms.push(PocketAtomDto {
                z: a.atomic_num,
                name: a.atom_name.clone(),
                x: a.coords[0],
                y: a.coords[1],
                z_coord: a.coords[2],
            });
        }
        let inv = 1.0 / (atoms.len().max(1) as f32);
        let centroid = [cx * inv, cy * inv, cz * inv];

        // Infer intra-residue covalent bonds for clean 3D residue stick visualization
        let mut bonds = Vec::new();
        for i in 0..atoms.len() {
            let ri = covalent_radius(atoms[i].z);
            for j in (i + 1)..atoms.len() {
                let rj = covalent_radius(atoms[j].z);
                let dx = atoms[i].x - atoms[j].x;
                let dy = atoms[i].y - atoms[j].y;
                let dz = atoms[i].z_coord - atoms[j].z_coord;
                let d = (dx * dx + dy * dy + dz * dz).sqrt();
                if d >= 0.45 && d <= ri + rj + 0.42 {
                    bonds.push((i as u16, j as u16));
                }
            }
        }

        out.push(PocketResidueDto {
            label,
            res_name,
            chain_id,
            res_seq,
            kind,
            centroid,
            atoms,
            bonds,
        });
    }
    out
}

fn compute_residue_contacts(
    mol: &Molecule,
    residues: &[PocketResidueDto],
) -> Vec<ResidueContactDto> {
    if residues.is_empty() {
        return Vec::new();
    }
    let mut contacts = Vec::new();
    for res in residues {
        let mut best_d = f32::INFINITY;
        let mut best_lig = [0.0f32; 3];
        let mut best_res = [0.0f32; 3];
        let mut best_hbond_d = f32::INFINITY;
        let mut best_hb_lig = [0.0f32; 3];
        let mut best_hb_res = [0.0f32; 3];

        for la in mol.heavy_atoms() {
            let l_polar = matches!(la.atomic_num, 7 | 8);
            for ra in &res.atoms {
                let dx = la.coords[0] - ra.x;
                let dy = la.coords[1] - ra.y;
                let dz = la.coords[2] - ra.z_coord;
                let d = (dx * dx + dy * dy + dz * dz).sqrt();
                if d < best_d {
                    best_d = d;
                    best_lig = la.coords;
                    best_res = [ra.x, ra.y, ra.z_coord];
                }
                if l_polar && matches!(ra.z, 7 | 8) && d < best_hbond_d {
                    best_hbond_d = d;
                    best_hb_lig = la.coords;
                    best_hb_res = [ra.x, ra.y, ra.z_coord];
                }
            }
        }

        if best_d < 2.65 {
            contacts.push(ResidueContactDto {
                label: res.label.clone(),
                res_kind: res.kind,
                interaction: "clash",
                dist: best_d,
                lig_pos: best_lig,
                res_pos: best_res,
            });
        } else if best_hbond_d <= 3.55 {
            contacts.push(ResidueContactDto {
                label: res.label.clone(),
                res_kind: res.kind,
                interaction: "hbond",
                dist: best_hbond_d,
                lig_pos: best_hb_lig,
                res_pos: best_hb_res,
            });
        } else if best_d <= 4.50 {
            contacts.push(ResidueContactDto {
                label: res.label.clone(),
                res_kind: res.kind,
                interaction: "contact",
                dist: best_d,
                lig_pos: best_lig,
                res_pos: best_res,
            });
        }
    }
    contacts.sort_by(|a, b| a.dist.total_cmp(&b.dist));
    contacts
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
        .map(|f| {
            let type_w = cff.weights[f.color_type as usize];
            let weight_scale = if type_w.abs() > 1e-6 {
                f.weight / type_w
            } else {
                1.0
            };
            ColorDto {
                kind: f.color_type.name(),
                x: f.coords[0],
                y: f.coords[1],
                z: f.coords[2],
                radius: f.radius,
                weight_scale,
            }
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
                "gpu_device": detected_gpu_label(),
                "threads": rayon::current_num_threads(),
                "default_query_sdf": DEFAULT_QUERY_SDF,
                "default_library_sdf": DEFAULT_PANEL_SDF,
                "default_pocket_pdb": DEFAULT_POCKET_PDB,
                "default_sar_sdf": DEFAULT_SAR_SDF,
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
    let mut query_mols = parse_text(&req.query_text, &req.query_format)?;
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

    // Apply per-sphere vROCS Query pharmacophore overrides (Muted=0.0, Normal=1.0, Required=2.5)
    if let Some(ref scales) = req.query_feature_scales {
        if let Some(q0) = query_mols.first_mut() {
            let mut feats = perceive_color_features(q0, &cff);
            for (f, &sc) in feats.iter_mut().zip(scales.iter()) {
                f.weight *= sc.clamp(0.0, 4.0);
            }
            q0.color_features = feats;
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

    let build_exclusions = |q_reps: &[ConformerRep]| -> (
        Option<Vec<Option<CanonicalExclusion>>>,
        Vec<PocketResidueDto>,
    ) {
        if let Some(rec_txt) = req
            .receptor_text
            .as_deref()
            .filter(|s| !s.trim().is_empty())
        {
            let fmt = req.receptor_format.as_deref().unwrap_or("pdb");
            let mut excls = Vec::with_capacity(query_mols.len());
            let mut pocket_residues = Vec::new();
            for (qi, (qm, qr)) in query_mols.iter().zip(q_reps.iter()).enumerate() {
                let ev = ExclusionVolume::from_text(rec_txt, fmt, qm, req.pocket_cutoff);
                if qi == 0 {
                    pocket_residues = build_pocket_residues(&ev);
                }
                excls.push(if ev.is_empty() {
                    None
                } else {
                    Some(ev.to_canonical(&qr.orig_to_canonical))
                });
            }
            (Some(excls), pocket_residues)
        } else {
            (None, Vec::new())
        }
    };

    let query_dtos: Vec<Mol3dDto> = query_mols.iter().map(|q| mol_to_dto(q, &cff)).collect();

    // Optional 3D-ROCS Gaussian Process QSAR potency model (trained on labeled SAR SDF)
    let qsar_model = if let Some(sar_txt) = req
        .sar_train_text
        .as_deref()
        .filter(|s| !s.trim().is_empty())
    {
        let train_mols = parse_text(sar_txt, "sdf")?;
        Some(QsarModel::fit_from_molecules(
            &train_mols,
            req.sar_tag.as_deref(),
            &scoring,
            opt_mode,
        )?)
    } else {
        None
    };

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
        let (excls, pocket_residues) = build_exclusions(&q_reps);

        let report = screen_prodb_multi(&q_reps, excls.as_deref(), &store, &cfg);

        let mut aligned_mols_for_qsar = Vec::with_capacity(report.hits.len());
        let mut hit_clashes = Vec::with_capacity(report.hits.len());
        let mut hit_dtos = Vec::with_capacity(report.hits.len());
        for hit in &report.hits {
            let mut aligned =
                store.reconstruct_aligned_molecule(hit.conf_index, &hit.transform, &cff);
            attach_sdf_props(&mut aligned, hit);
            let contacts = compute_residue_contacts(&aligned, &pocket_residues);
            let mut sdf_buf = Vec::new();
            let _ = write_sdf(&mut sdf_buf, std::slice::from_ref(&aligned));
            let aligned_sdf = String::from_utf8(sdf_buf).unwrap_or_default();

            hit_clashes.push(hit.scores.clash_score);
            hit_dtos.push(HitDto {
                rank: hit.rank,
                name: hit.conf_name.clone(),
                mol_name: hit.mol_name.clone(),
                query_name: hit.query_name.clone(),
                best_query_index: hit.best_query_index,
                scores: hit.scores,
                mol3d: mol_to_dto(&aligned, &cff),
                props: compute_mol_props(&aligned),
                aligned_sdf,
                residue_contacts: contacts,
                potency: None,
            });
            aligned_mols_for_qsar.push(aligned);
        }

        let qsar_cv = if let Some(ref model) = qsar_model {
            let preds = model.predict_molecules(&aligned_mols_for_qsar, Some(&hit_clashes))?;
            for (dto, pred) in hit_dtos.iter_mut().zip(preds) {
                dto.potency = Some(pred);
            }
            Some(model.cv_metrics.clone())
        } else {
            None
        };

        return Ok(ScreenResponse {
            queries: query_dtos,
            pocket_residues,
            qsar_cv,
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
    let (excls, pocket_residues) = build_exclusions(&q_reps);

    let lib_reps: Vec<ConformerRep> = lib_mols
        .par_iter()
        .filter_map(|m| ConformerRep::from_molecule(m, &scoring).ok())
        .collect();

    let report = screen_slice_multi(&q_reps, excls.as_deref(), &lib_reps, &cfg);

    let mut aligned_mols_for_qsar = Vec::with_capacity(report.hits.len());
    let mut hit_clashes = Vec::with_capacity(report.hits.len());
    let mut hit_dtos = Vec::with_capacity(report.hits.len());
    for hit in &report.hits {
        if let Some(orig) = lib_mols.get(hit.conf_index) {
            let mut with_feats = orig.clone();
            with_feats.color_features = perceive_color_features(orig, &cff);
            let mut aligned =
                with_feats.transformed(hit.transform.rotation_matrix(), hit.transform.trans);
            attach_sdf_props(&mut aligned, hit);
            let contacts = compute_residue_contacts(&aligned, &pocket_residues);

            let mut sdf_buf = Vec::new();
            let _ = write_sdf(&mut sdf_buf, std::slice::from_ref(&aligned));
            let aligned_sdf = String::from_utf8(sdf_buf).unwrap_or_default();

            hit_clashes.push(hit.scores.clash_score);
            hit_dtos.push(HitDto {
                rank: hit.rank,
                name: hit.conf_name.clone(),
                mol_name: hit.mol_name.clone(),
                query_name: hit.query_name.clone(),
                best_query_index: hit.best_query_index,
                scores: hit.scores,
                mol3d: mol_to_dto(&aligned, &cff),
                props: compute_mol_props(&aligned),
                aligned_sdf,
                residue_contacts: contacts,
                potency: None,
            });
            aligned_mols_for_qsar.push(aligned);
        }
    }

    let qsar_cv = if let Some(ref model) = qsar_model {
        let preds = model.predict_molecules(&aligned_mols_for_qsar, Some(&hit_clashes))?;
        for (dto, pred) in hit_dtos.iter_mut().zip(preds) {
            dto.potency = Some(pred);
        }
        Some(model.cv_metrics.clone())
    } else {
        None
    };

    Ok(ScreenResponse {
        queries: query_dtos,
        pocket_residues,
        qsar_cv,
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

    if req.use_gpu {
        #[cfg(feature = "gpu")]
        {
            let screener = pandarocs_core::GpuScreener::new()?;
            let refine_starts = req.optimize_top_starts.unwrap_or(1).clamp(1, 4) as u32;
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
            return Ok(serde_json::json!({
                "conformers": rep.total_conformers,
                "atoms": atoms,
                "opt_mode": req.opt_mode,
                "gen_secs": gen_secs,
                "elapsed_secs": rep.gpu_compute_secs,
                "end_to_end_secs": rep.total_secs,
                "conformers_per_sec": rep.compute_conformers_per_sec,
                "est_1m_secs": 1_000_000.0 / rep.compute_conformers_per_sec.max(1.0),
                "simd_backend": format!("{} ({})", rep.device.name, rep.device.backend),
                "threads": rayon::current_num_threads(),
            }));
        }
        #[cfg(not(feature = "gpu"))]
        {
            anyhow::bail!("GPU feature not compiled into this binary");
        }
    }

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
