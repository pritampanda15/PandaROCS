//! Receptor binding-pocket exclusion volumes & residue mapping (PDB & mmCIF parsing + analytical Gaussian clash penalty).
//!
//! Preserves residue identity (`res_name`, `chain_id`, `res_seq`, `atom_name`, `atomic_num`)
//! so both BFGS steric clash avoidance and interactive 3D residue mapping / contact analysis work seamlessly.

use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::element::{atomic_number_from_symbol, is_heavy, vdw_radius};
use crate::error::Result;
use crate::math::RigidTransform;
use crate::molecule::Molecule;

/// A single heavy atom belonging to a receptor binding-pocket residue.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExclusionSphere {
    pub coords: [f32; 3],
    pub radius: f32,
    pub weight: f32,
    /// Atomic number (e.g., 6=C, 7=N, 8=O, 16=S).
    #[serde(default = "default_carbon")]
    pub atomic_num: u8,
    /// 3-letter PDB residue name (e.g., "ARG", "TYR", "SER").
    #[serde(default)]
    pub res_name: String,
    /// Chain identifier (e.g., "A").
    #[serde(default)]
    pub chain_id: String,
    /// Residue sequence number (e.g., 120).
    #[serde(default)]
    pub res_seq: i32,
    /// PDB atom name (e.g., "NH1", "OG", "CG1").
    #[serde(default)]
    pub atom_name: String,
}

fn default_carbon() -> u8 {
    6
}

impl ExclusionSphere {
    /// Convenience constructor for a manual steric exclusion sphere without residue metadata.
    pub fn custom(coords: [f32; 3], radius: f32, weight: f32) -> Self {
        Self {
            coords,
            radius,
            weight,
            atomic_num: 6,
            res_name: "EXC".to_string(),
            chain_id: "".to_string(),
            res_seq: 0,
            atom_name: "X".to_string(),
        }
    }

    /// Short human-readable residue identifier (e.g., `"ARG120"` or `"A:ARG120"`).
    pub fn residue_label(&self) -> String {
        if self.res_name.is_empty() {
            "EXC".to_string()
        } else if self.res_seq > 0 {
            format!("{}{}", self.res_name, self.res_seq)
        } else {
            self.res_name.clone()
        }
    }
}

/// Collection of receptor pocket atoms/exclusion spheres with residue metadata.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExclusionVolume {
    pub spheres: Vec<ExclusionSphere>,
}

/// Pre-canonicalized SoA view of exclusion spheres in the query's canonical inertial frame.
#[derive(Debug, Clone, Default)]
pub struct CanonicalExclusion {
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    pub z: Vec<f32>,
    /// Gaussian decay constant `gamma = 2 / (r_e^2)`.
    pub alpha: Vec<f32>,
    pub weight: Vec<f32>,
}

struct RawPocketAtom {
    atomic_num: u8,
    coords: [f32; 3],
    res_name: String,
    chain_id: String,
    res_seq: i32,
    atom_name: String,
}

impl ExclusionVolume {
    /// Extracts pocket heavy atoms & residue metadata from a `.pdb` or `.cif`/`.mmcif` receptor file
    /// within `pocket_cutoff` Angstroms of any heavy atom of `query`.
    pub fn from_receptor_file(
        path: impl AsRef<Path>,
        query: &Molecule,
        pocket_cutoff: f32,
    ) -> Result<Self> {
        let path = path.as_ref();
        let text = std::fs::read_to_string(path)?;
        let lower = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if lower.ends_with(".cif") || lower.ends_with(".mmcif") {
            Ok(Self::from_mmcif_str(&text, query, pocket_cutoff))
        } else {
            Ok(Self::from_pdb_str(&text, query, pocket_cutoff))
        }
    }

    /// Parses pocket heavy atoms & residue metadata from PDB text (`ATOM` records; skips waters & H).
    pub fn from_pdb_str(pdb: &str, query: &Molecule, pocket_cutoff: f32) -> Self {
        let mut raw_atoms: Vec<RawPocketAtom> = Vec::new();
        for line in pdb.lines() {
            if !line.starts_with("ATOM  ") || line.len() < 54 {
                continue;
            }
            let res_name = line[17..20].trim().to_string();
            if matches!(res_name.as_str(), "HOH" | "WAT" | "DOD" | "SOL") {
                continue;
            }
            let atom_name = line[12..16].trim().to_string();
            let chain_id = line[21..22].trim().to_string();
            let res_seq = line[22..26].trim().parse::<i32>().unwrap_or(0);
            let x = match line[30..38].trim().parse::<f32>() {
                Ok(v) => v,
                Err(_) => continue,
            };
            let y = match line[38..46].trim().parse::<f32>() {
                Ok(v) => v,
                Err(_) => continue,
            };
            let z = match line[46..54].trim().parse::<f32>() {
                Ok(v) => v,
                Err(_) => continue,
            };
            let elem_str = if line.len() >= 78 && !line[76..78].trim().is_empty() {
                line[76..78].trim()
            } else {
                atom_name.trim_start_matches(|c: char| c.is_ascii_digit())
            };
            let atomic_num = atomic_number_from_symbol(elem_str);
            if is_heavy(atomic_num) {
                raw_atoms.push(RawPocketAtom {
                    atomic_num,
                    coords: [x, y, z],
                    res_name,
                    chain_id,
                    res_seq,
                    atom_name,
                });
            }
        }
        Self::filter_pocket(&raw_atoms, query, pocket_cutoff)
    }

    /// Parses pocket heavy atoms & residue metadata from mmCIF text (`_atom_site.` loop).
    pub fn from_mmcif_str(cif: &str, query: &Molecule, pocket_cutoff: f32) -> Self {
        let mut raw_atoms: Vec<RawPocketAtom> = Vec::new();
        let reader = BufReader::new(cif.as_bytes());
        let mut in_atom_loop = false;
        let mut col_idx = 0usize;
        let mut idx_group = None;
        let mut idx_comp = None;
        let mut idx_chain = None;
        let mut idx_seq = None;
        let mut idx_atom = None;
        let mut idx_elem = None;
        let mut idx_x = None;
        let mut idx_y = None;
        let mut idx_z = None;

        for line_res in reader.lines() {
            let line = match line_res {
                Ok(l) => l,
                Err(_) => break,
            };
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            if trimmed == "loop_" {
                in_atom_loop = false;
                col_idx = 0;
                idx_group = None;
                idx_comp = None;
                idx_chain = None;
                idx_seq = None;
                idx_atom = None;
                idx_elem = None;
                idx_x = None;
                idx_y = None;
                idx_z = None;
                continue;
            }
            if trimmed.starts_with("_atom_site.") {
                in_atom_loop = true;
                match trimmed {
                    "_atom_site.group_PDB" => idx_group = Some(col_idx),
                    "_atom_site.label_comp_id" | "_atom_site.auth_comp_id" => {
                        if idx_comp.is_none() {
                            idx_comp = Some(col_idx);
                        }
                    }
                    "_atom_site.auth_asym_id" | "_atom_site.label_asym_id" => {
                        if idx_chain.is_none() {
                            idx_chain = Some(col_idx);
                        }
                    }
                    "_atom_site.auth_seq_id" | "_atom_site.label_seq_id" => {
                        if idx_seq.is_none() {
                            idx_seq = Some(col_idx);
                        }
                    }
                    "_atom_site.label_atom_id" | "_atom_site.auth_atom_id" => {
                        if idx_atom.is_none() {
                            idx_atom = Some(col_idx);
                        }
                    }
                    "_atom_site.type_symbol" => idx_elem = Some(col_idx),
                    "_atom_site.Cartn_x" => idx_x = Some(col_idx),
                    "_atom_site.Cartn_y" => idx_y = Some(col_idx),
                    "_atom_site.Cartn_z" => idx_z = Some(col_idx),
                    _ => {}
                }
                col_idx += 1;
                continue;
            }
            if in_atom_loop {
                if trimmed.starts_with('_') {
                    in_atom_loop = false;
                    continue;
                }
                let cols: Vec<&str> = trimmed.split_whitespace().collect();
                if let (Some(ix), Some(iy), Some(iz)) = (idx_x, idx_y, idx_z) {
                    if cols.len() <= ix.max(iy).max(iz) {
                        continue;
                    }
                    if let Some(ig) = idx_group {
                        if cols.get(ig).copied() != Some("ATOM") {
                            continue;
                        }
                    }
                    let res_name = idx_comp
                        .and_then(|ic| cols.get(ic).copied())
                        .unwrap_or("RES");
                    if matches!(res_name, "HOH" | "WAT" | "DOD" | "SOL") {
                        continue;
                    }
                    let elem = idx_elem.and_then(|ie| cols.get(ie).copied()).unwrap_or("C");
                    let z_num = atomic_number_from_symbol(elem);
                    if !is_heavy(z_num) {
                        continue;
                    }
                    if let (Ok(x), Ok(y), Ok(z)) = (
                        cols[ix].parse::<f32>(),
                        cols[iy].parse::<f32>(),
                        cols[iz].parse::<f32>(),
                    ) {
                        raw_atoms.push(RawPocketAtom {
                            atomic_num: z_num,
                            coords: [x, y, z],
                            res_name: res_name.to_string(),
                            chain_id: idx_chain
                                .and_then(|ic| cols.get(ic).copied())
                                .unwrap_or("A")
                                .to_string(),
                            res_seq: idx_seq
                                .and_then(|is| cols.get(is).and_then(|s| s.parse::<i32>().ok()))
                                .unwrap_or(0),
                            atom_name: idx_atom
                                .and_then(|ia| cols.get(ia).copied())
                                .unwrap_or(elem)
                                .to_string(),
                        });
                    }
                }
            }
        }
        Self::filter_pocket(&raw_atoms, query, pocket_cutoff)
    }

    fn filter_pocket(raw_atoms: &[RawPocketAtom], query: &Molecule, pocket_cutoff: f32) -> Self {
        let q_coords: Vec<[f32; 3]> = query.heavy_atoms().map(|a| a.coords).collect();
        if q_coords.is_empty() {
            return Self::default();
        }
        let max_d2 = pocket_cutoff.max(2.0).powi(2);
        let min_d2 = 1.2f32.powi(2);

        // Keep entire residues if at least one heavy atom of that residue lies within pocket_cutoff
        // so rendered residue side-chains remain intact and chemically recognizable!
        let mut active_residues: std::collections::HashSet<(String, i32, String)> =
            std::collections::HashSet::new();
        for a in raw_atoms {
            let mut best_d2 = f32::INFINITY;
            for q in &q_coords {
                let dx = a.coords[0] - q[0];
                let dy = a.coords[1] - q[1];
                let dz = a.coords[2] - q[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < best_d2 {
                    best_d2 = d2;
                }
            }
            if best_d2 <= max_d2 && best_d2 >= min_d2 {
                active_residues.insert((a.chain_id.clone(), a.res_seq, a.res_name.clone()));
            }
        }

        let mut spheres = Vec::new();
        for a in raw_atoms {
            let key = (a.chain_id.clone(), a.res_seq, a.res_name.clone());
            if !active_residues.contains(&key) {
                continue;
            }
            // Still guard against overlapping co-crystal atoms (< 1.2 Å from query)
            let too_close = q_coords.iter().any(|q| {
                let dx = a.coords[0] - q[0];
                let dy = a.coords[1] - q[1];
                let dz = a.coords[2] - q[2];
                dx * dx + dy * dy + dz * dz < min_d2
            });
            if too_close {
                continue;
            }
            spheres.push(ExclusionSphere {
                coords: a.coords,
                radius: vdw_radius(a.atomic_num) * 0.85,
                weight: 1.0,
                atomic_num: a.atomic_num,
                res_name: a.res_name.clone(),
                chain_id: a.chain_id.clone(),
                res_seq: a.res_seq,
                atom_name: a.atom_name.clone(),
            });
        }
        Self { spheres }
    }

    pub fn from_text(text: &str, format_hint: &str, query: &Molecule, pocket_cutoff: f32) -> Self {
        let lower = format_hint.to_ascii_lowercase();
        if lower.contains("cif") || text.contains("_atom_site.Cartn_x") {
            Self::from_mmcif_str(text, query, pocket_cutoff)
        } else {
            Self::from_pdb_str(text, query, pocket_cutoff)
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.spheres.is_empty()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.spheres.len()
    }

    pub fn to_canonical(&self, query_orig_to_canonical: &RigidTransform) -> CanonicalExclusion {
        let n = self.spheres.len();
        let mut x = Vec::with_capacity(n);
        let mut y = Vec::with_capacity(n);
        let mut z = Vec::with_capacity(n);
        let mut alpha = Vec::with_capacity(n);
        let mut weight = Vec::with_capacity(n);
        for s in &self.spheres {
            let c = query_orig_to_canonical.apply(s.coords);
            x.push(c[0]);
            y.push(c[1]);
            z.push(c[2]);
            let r = s.radius.max(0.4);
            alpha.push(2.0 / (r * r));
            weight.push(s.weight);
        }
        CanonicalExclusion {
            x,
            y,
            z,
            alpha,
            weight,
        }
    }
}

pub fn open_receptor_file(path: impl AsRef<Path>) -> Result<File> {
    Ok(File::open(path)?)
}
