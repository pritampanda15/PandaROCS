//! Core molecular graph, 3D coordinates, and ROCS-style pharmacophore ("color") structures.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

use crate::element::{is_heavy, vdw_radius};

/// Bond order representation supporting Kekule and aromatic/delocalized bonds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u8)]
pub enum BondOrder {
    Single = 1,
    Double = 2,
    Triple = 3,
    Aromatic = 4,
}

impl BondOrder {
    /// Effective bond order contribution for valence / implicit H calculation (multiplied by 2).
    #[inline]
    pub fn twice_order(self) -> u8 {
        match self {
            BondOrder::Single => 2,
            BondOrder::Double => 4,
            BondOrder::Triple => 6,
            BondOrder::Aromatic => 3,
        }
    }

    pub fn from_sdf_code(code: u8) -> Self {
        match code {
            1 => BondOrder::Single,
            2 => BondOrder::Double,
            3 => BondOrder::Triple,
            4 => BondOrder::Aromatic,
            _ => BondOrder::Single,
        }
    }

    pub fn to_sdf_code(self) -> u8 {
        self as u8
    }
}

/// A 3D atom in a molecule or conformer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Atom {
    pub atomic_num: u8,
    pub coords: [f32; 3],
    pub formal_charge: i8,
    pub is_aromatic: bool,
    /// Optional SYBYL / MOL2 atom type (e.g., "C.ar", "N.am", "O.co2") when parsed from MOL2.
    pub sybyl_type: Option<String>,
}

impl Atom {
    pub fn new(atomic_num: u8, coords: [f32; 3]) -> Self {
        Self {
            atomic_num,
            coords,
            formal_charge: 0,
            is_aromatic: false,
            sybyl_type: None,
        }
    }

    #[inline]
    pub fn is_heavy(&self) -> bool {
        is_heavy(self.atomic_num)
    }

    #[inline]
    pub fn radius(&self) -> f32 {
        vdw_radius(self.atomic_num)
    }
}

/// An undirected covalent bond between two atom indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Bond {
    pub a: u32,
    pub b: u32,
    pub order: BondOrder,
}

/// The six standard OpenEye ROCS Implicit Mills-Dean pharmacophore ("color") feature types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[repr(u8)]
pub enum ColorType {
    /// Hydrogen-bond donor (N-H, O-H, S-H)
    Donor = 0,
    /// Hydrogen-bond acceptor (lone-pair N, O, carbonyls)
    Acceptor = 1,
    /// Positively charged / basic center at physiological pH
    Cation = 2,
    /// Negatively charged / acidic center at physiological pH
    Anion = 3,
    /// Non-polar hydrophobic center
    Hydrophobe = 4,
    /// Aromatic (and conjugated) ring centroid
    Ring = 5,
}

impl ColorType {
    pub const COUNT: usize = 6;

    pub const ALL: [ColorType; Self::COUNT] = [
        ColorType::Donor,
        ColorType::Acceptor,
        ColorType::Cation,
        ColorType::Anion,
        ColorType::Hydrophobe,
        ColorType::Ring,
    ];

    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(ColorType::Donor),
            1 => Some(ColorType::Acceptor),
            2 => Some(ColorType::Cation),
            3 => Some(ColorType::Anion),
            4 => Some(ColorType::Hydrophobe),
            5 => Some(ColorType::Ring),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            ColorType::Donor => "Donor",
            ColorType::Acceptor => "Acceptor",
            ColorType::Cation => "Cation",
            ColorType::Anion => "Anion",
            ColorType::Hydrophobe => "Hydrophobe",
            ColorType::Ring => "Ring",
        }
    }
}

/// A 3D pharmacophore ("color") feature attached to a molecule.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ColorFeature {
    pub color_type: ColorType,
    pub coords: [f32; 3],
    pub radius: f32,
    pub weight: f32,
}

/// Customizable ROCS-style color force field parameters (defaults to Implicit Mills-Dean).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColorForceField {
    /// Per-feature-type Gaussian radius in Angstroms.
    pub radii: [f32; ColorType::COUNT],
    /// Per-feature-type interaction weights.
    pub weights: [f32; ColorType::COUNT],
    /// 6x6 symmetric interaction matrix between ColorTypes (diagonal = 1.0 by default).
    pub interaction_matrix: [[f32; ColorType::COUNT]; ColorType::COUNT],
    /// Whether to include aliphatic (non-aromatic) 5/6-membered rings as Ring features.
    pub include_aliphatic_rings: bool,
    /// Minimum distance (Angstroms) to merge nearby hydrophobic atoms into a single hydrophobe centroid.
    /// Set to 0.0 to keep per-atom hydrophobic features.
    pub hydrophobe_cluster_radius: f32,
}

impl Default for ColorForceField {
    fn default() -> Self {
        Self::implicit_mills_dean()
    }
}

impl ColorForceField {
    /// Standard ROCS Implicit Mills-Dean inspired color force field.
    pub fn implicit_mills_dean() -> Self {
        let mut interaction_matrix = [[0.0f32; ColorType::COUNT]; ColorType::COUNT];
        for (i, row) in interaction_matrix.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        Self {
            // Standard 1.0 Å color Gaussian radii (Rings slightly broader at 1.2 Å to tolerate tilt)
            radii: [1.0, 1.0, 1.0, 1.0, 1.0, 1.2],
            // Mills-Dean balanced weights (polar H-bond & ionizable features weighted 1.0;
            // hydrophobes slightly down-weighted so large alkyl groups don't dominate polar matches)
            weights: [1.0, 1.0, 1.2, 1.2, 0.75, 1.0],
            interaction_matrix,
            include_aliphatic_rings: false,
            hydrophobe_cluster_radius: 1.8,
        }
    }

    #[inline]
    pub fn interaction(&self, a: ColorType, b: ColorType) -> f32 {
        self.interaction_matrix[a as usize][b as usize]
    }
}

/// A 3D molecular conformer with connectivity, metadata, and optional perceived color features.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Molecule {
    pub name: String,
    pub atoms: Vec<Atom>,
    pub bonds: Vec<Bond>,
    pub properties: BTreeMap<String, String>,
    pub color_features: Vec<ColorFeature>,
}

impl Molecule {
    pub fn new(name: impl Into<String>, atoms: Vec<Atom>, bonds: Vec<Bond>) -> Self {
        Self {
            name: name.into(),
            atoms,
            bonds,
            properties: BTreeMap::new(),
            color_features: Vec::new(),
        }
    }

    /// Number of heavy (non-hydrogen) atoms.
    pub fn heavy_atom_count(&self) -> usize {
        self.atoms.iter().filter(|a| a.is_heavy()).count()
    }

    /// Returns the base molecule name (stripping conformer suffix like `_conf_3` or `_12` if present,
    /// or falling back to full name).
    pub fn base_mol_name(&self) -> &str {
        if let Some(pos) = self.name.rfind("_conf") {
            return &self.name[..pos];
        }
        if let Some(pos) = self.name.rfind('#') {
            return &self.name[..pos];
        }
        &self.name
    }

    /// Returns an iterator over heavy atoms.
    pub fn heavy_atoms(&self) -> impl Iterator<Item = &Atom> {
        self.atoms.iter().filter(|a| a.is_heavy())
    }

    /// Returns a clone of the molecule with all atom and color coordinates rigidly transformed
    /// by `x' = R * x + t`.
    pub fn transformed(&self, rot: [[f32; 3]; 3], trans: [f32; 3]) -> Self {
        let mut out = self.clone();
        for atom in &mut out.atoms {
            let [x, y, z] = atom.coords;
            atom.coords = [
                rot[0][0] * x + rot[0][1] * y + rot[0][2] * z + trans[0],
                rot[1][0] * x + rot[1][1] * y + rot[1][2] * z + trans[1],
                rot[2][0] * x + rot[2][1] * y + rot[2][2] * z + trans[2],
            ];
        }
        for feat in &mut out.color_features {
            let [x, y, z] = feat.coords;
            feat.coords = [
                rot[0][0] * x + rot[0][1] * y + rot[0][2] * z + trans[0],
                rot[1][0] * x + rot[1][1] * y + rot[1][2] * z + trans[1],
                rot[2][0] * x + rot[2][1] * y + rot[2][2] * z + trans[2],
            ];
        }
        out
    }
}
