//! Receptor binding-pocket exclusion volumes (PDB & mmCIF parsing + analytical Gaussian clash penalty).
//!
//! Prevents aligned ligand poses from protruding into the protein pocket wall during BFGS
//! optimization—matching and extending OpenEye ROCS's `-protein` / exclusion volume mode.

use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::element::{atomic_number_from_symbol, is_heavy, vdw_radius};
use crate::error::Result;
use crate::math::RigidTransform;
use crate::molecule::Molecule;

/// A single spherical receptor exclusion zone in 3D space.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ExclusionSphere {
    pub coords: [f32; 3],
    pub radius: f32,
    pub weight: f32,
}

/// Collection of receptor pocket exclusion spheres in both original and query-canonical frames.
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
    /// Gaussian decay constant `gamma = 1 / (r_e^2)`.
    pub alpha: Vec<f32>,
    pub weight: Vec<f32>,
}

impl ExclusionVolume {
    /// Extracts pocket heavy-atom exclusion spheres from a `.pdb` or `.cif`/`.mmcif` receptor file
    /// within `pocket_cutoff` Angstroms of any heavy atom of `query`.
    ///
    /// Automatically excludes water (`HOH`/`WAT`), hydrogens, and any receptor atoms closer than
    /// `min_dist_from_query` (default `1.2 Å`, preventing self-clashes if the PDB still contains
    /// the co-crystallized reference ligand).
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

    /// Parses pocket exclusion spheres from PDB text (`ATOM` records; skips `HOH`/`WAT` & H).
    pub fn from_pdb_str(pdb: &str, query: &Molecule, pocket_cutoff: f32) -> Self {
        let mut raw_atoms: Vec<(u8, [f32; 3])> = Vec::new();
        for line in pdb.lines() {
            if !line.starts_with("ATOM  ") {
                continue;
            }
            if line.len() < 54 {
                continue;
            }
            let res_name = line[17..20].trim();
            if matches!(res_name, "HOH" | "WAT" | "DOD" | "SOL") {
                continue;
            }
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
                line[12..16]
                    .trim()
                    .trim_start_matches(|c: char| c.is_ascii_digit())
            };
            let atomic_num = atomic_number_from_symbol(elem_str);
            if is_heavy(atomic_num) {
                raw_atoms.push((atomic_num, [x, y, z]));
            }
        }
        Self::filter_pocket(&raw_atoms, query, pocket_cutoff)
    }

    /// Parses pocket exclusion spheres from mmCIF text (`_atom_site.` loop).
    pub fn from_mmcif_str(cif: &str, query: &Molecule, pocket_cutoff: f32) -> Self {
        let mut raw_atoms: Vec<(u8, [f32; 3])> = Vec::new();
        let reader = BufReader::new(cif.as_bytes());
        let mut in_atom_loop = false;
        let mut col_idx = 0usize;
        let mut idx_group = None;
        let mut idx_comp = None;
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
                    if let Some(ic) = idx_comp {
                        if matches!(cols.get(ic).copied(), Some("HOH" | "WAT" | "DOD" | "SOL")) {
                            continue;
                        }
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
                        raw_atoms.push((z_num, [x, y, z]));
                    }
                }
            }
        }
        Self::filter_pocket(&raw_atoms, query, pocket_cutoff)
    }

    fn filter_pocket(raw_atoms: &[(u8, [f32; 3])], query: &Molecule, pocket_cutoff: f32) -> Self {
        let q_coords: Vec<[f32; 3]> = query.heavy_atoms().map(|a| a.coords).collect();
        if q_coords.is_empty() {
            return Self::default();
        }
        let max_d2 = pocket_cutoff.max(2.0).powi(2);
        let min_d2 = 1.2f32.powi(2); // skip overlapping co-crystal ligand atoms if accidentally in ATOM records

        let mut spheres = Vec::new();
        for &(z, pos) in raw_atoms {
            let mut best_d2 = f32::INFINITY;
            for q in &q_coords {
                let dx = pos[0] - q[0];
                let dy = pos[1] - q[1];
                let dz = pos[2] - q[2];
                let d2 = dx * dx + dy * dy + dz * dz;
                if d2 < best_d2 {
                    best_d2 = d2;
                }
            }
            if best_d2 <= max_d2 && best_d2 >= min_d2 {
                // Slightly soft receptor exclusion radius (0.85 * VdW) to tolerate minor induced fit
                spheres.push(ExclusionSphere {
                    coords: pos,
                    radius: vdw_radius(z) * 0.85,
                    weight: 1.0,
                });
            }
        }
        Self { spheres }
    }

    /// Reads either PDB or mmCIF from an arbitrary `File` (helper for CLI/UI).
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

    /// Transforms exclusion spheres into the query's canonical inertial frame for fast BFGS evaluation.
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
            // Smooth Gaussian steric radius exponent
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

/// Helper to check whether a file exists and is readable (used by CLI validation).
pub fn open_receptor_file(path: impl AsRef<Path>) -> Result<File> {
    Ok(File::open(path)?)
}
