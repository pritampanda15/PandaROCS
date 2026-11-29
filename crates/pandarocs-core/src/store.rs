//! Memory-mapped zero-copy binary conformer store (`.prodb`).
//!
//! Stores pre-canonicalized, 32-byte SIMD-aligned Structure-of-Arrays (SoA) atom & pharmacophore
//! pools alongside precomputed self-overlaps and inertial frames for multi-million conformer screening.

use bytemuck::{cast_slice, from_bytes, Pod, Zeroable};
use memmap2::Mmap;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use crate::error::{PandaRocsError, Result};
use crate::gaussian::{ConformerRep, ConformerView, RadiiMode, ScoringParams};
use crate::math::RigidTransform;
use crate::molecule::Molecule;

pub const PRODB_MAGIC: [u8; 8] = *b"PRODB001";
pub const PRODB_VERSION: u32 = 1;
const ALIGN_BYTES: usize = 32;

/// Fixed 128-byte binary header for `.prodb` conformer databases.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ProdbHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub num_conformers: u64,
    pub num_molecules: u64,
    pub records_offset: u64,
    pub atom_pool_offset: u64,
    pub total_padded_atoms: u64,
    pub color_pool_offset: u64,
    pub color_type_offset: u64,
    pub total_colors: u64,
    pub names_offset: u64,
    pub names_len: u64,
    pub gaussian_p: f64,
    pub reserved: [u64; 3],
}

/// Fixed 112-byte index entry per conformer inside `.prodb`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct ConformerRecord {
    pub atom_offset: u64,
    pub color_offset: u64,
    pub name_offset: u64,
    pub mol_name_offset: u64,
    pub name_len: u32,
    pub mol_name_len: u32,
    pub num_atoms: u32,
    pub padded_atoms: u32,
    pub num_colors: u32,
    pub mol_id: u32,
    pub self_shape_overlap: f32,
    pub self_color_overlap: f32,
    pub principal_moments: [f32; 3],
    pub bounding_radius: f32,
    pub orig_to_can_quat: [f32; 4],
    pub orig_to_can_trans: [f32; 3],
    pub _pad: u32,
}

/// Summary metadata reported by `ProdbStore::stats()`.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ProdbStats {
    pub version: u32,
    pub num_conformers: u64,
    pub num_molecules: u64,
    pub total_atoms: u64,
    pub total_padded_atoms: u64,
    pub total_colors: u64,
    pub avg_atoms_per_conf: f64,
    pub avg_colors_per_conf: f64,
    pub file_size_bytes: u64,
    pub radii_mode: RadiiMode,
    pub gaussian_p: f64,
}

/// Builder for creating a memory-mapped `.prodb` conformer database.
pub struct ProdbBuilder {
    params: ScoringParams,
    records: Vec<ConformerRecord>,
    mol_id_map: HashMap<String, u32>,
    atom_x: Vec<f32>,
    atom_y: Vec<f32>,
    atom_z: Vec<f32>,
    atom_alpha: Vec<f32>,
    atom_amp: Vec<f32>,
    color_x: Vec<f32>,
    color_y: Vec<f32>,
    color_z: Vec<f32>,
    color_alpha: Vec<f32>,
    color_weight: Vec<f32>,
    color_type: Vec<u8>,
    names_buf: Vec<u8>,
}

impl ProdbBuilder {
    pub fn new(params: ScoringParams) -> Self {
        Self {
            params,
            records: Vec::new(),
            mol_id_map: HashMap::new(),
            atom_x: Vec::new(),
            atom_y: Vec::new(),
            atom_z: Vec::new(),
            atom_alpha: Vec::new(),
            atom_amp: Vec::new(),
            color_x: Vec::new(),
            color_y: Vec::new(),
            color_z: Vec::new(),
            color_alpha: Vec::new(),
            color_weight: Vec::new(),
            color_type: Vec::new(),
            names_buf: Vec::new(),
        }
    }

    /// Adds a single pre-built `ConformerRep`.
    pub fn push_conformer(&mut self, rep: &ConformerRep) {
        let next_mol_id = self.mol_id_map.len() as u32;
        let mol_id = *self
            .mol_id_map
            .entry(rep.mol_name.clone())
            .or_insert(next_mol_id);

        let atom_offset = self.atom_x.len() as u64;
        self.atom_x.extend_from_slice(&rep.atom_x);
        self.atom_y.extend_from_slice(&rep.atom_y);
        self.atom_z.extend_from_slice(&rep.atom_z);
        self.atom_alpha.extend_from_slice(&rep.atom_alpha);
        self.atom_amp.extend_from_slice(&rep.atom_amp);

        let color_offset = self.color_x.len() as u64;
        self.color_x.extend_from_slice(&rep.color_x);
        self.color_y.extend_from_slice(&rep.color_y);
        self.color_z.extend_from_slice(&rep.color_z);
        self.color_alpha.extend_from_slice(&rep.color_alpha);
        self.color_weight.extend_from_slice(&rep.color_weight);
        self.color_type.extend_from_slice(&rep.color_type);

        let name_offset = self.names_buf.len() as u64;
        self.names_buf.extend_from_slice(rep.name.as_bytes());
        let name_len = rep.name.len() as u32;

        let mol_name_offset = if rep.mol_name == rep.name {
            name_offset
        } else {
            let off = self.names_buf.len() as u64;
            self.names_buf.extend_from_slice(rep.mol_name.as_bytes());
            off
        };
        let mol_name_len = rep.mol_name.len() as u32;

        self.records.push(ConformerRecord {
            atom_offset,
            color_offset,
            name_offset,
            mol_name_offset,
            name_len,
            mol_name_len,
            num_atoms: rep.num_atoms as u32,
            padded_atoms: rep.padded_atoms as u32,
            num_colors: rep.num_colors as u32,
            mol_id,
            self_shape_overlap: rep.self_shape_overlap,
            self_color_overlap: rep.self_color_overlap,
            principal_moments: rep.principal_moments,
            bounding_radius: rep.bounding_radius,
            orig_to_can_quat: rep.orig_to_canonical.quat,
            orig_to_can_trans: rep.orig_to_canonical.trans,
            _pad: 0,
        });
    }

    /// Processes a batch of `Molecule`s in parallel using `rayon` and appends valid conformers.
    /// Returns the number of conformers added and skipped.
    pub fn push_molecules_parallel(&mut self, molecules: &[Molecule]) -> (usize, usize) {
        let params = &self.params;
        let reps: Vec<Option<ConformerRep>> = molecules
            .par_iter()
            .map(|m| ConformerRep::from_molecule(m, params).ok())
            .collect();

        let mut added = 0usize;
        let mut skipped = 0usize;
        for rep_opt in reps {
            if let Some(rep) = rep_opt {
                self.push_conformer(&rep);
                added += 1;
            } else {
                skipped += 1;
            }
        }
        (added, skipped)
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Serializes the conformer store to a 32-byte aligned binary `.prodb` file.
    pub fn write_to_file(self, path: impl AsRef<Path>) -> Result<ProdbStats> {
        let total_padded_atoms = self.atom_x.len() as u64;
        let total_colors = self.color_x.len() as u64;
        let num_conformers = self.records.len() as u64;
        let num_molecules = self.mol_id_map.len() as u64;

        let header_size = std::mem::size_of::<ProdbHeader>();
        let records_offset = align_up(header_size, ALIGN_BYTES);
        let records_bytes = self.records.len() * std::mem::size_of::<ConformerRecord>();

        let atom_pool_offset = align_up(records_offset + records_bytes, ALIGN_BYTES);
        let atom_array_bytes = self.atom_x.len() * std::mem::size_of::<f32>();
        let atom_pool_bytes = 5 * atom_array_bytes;

        let color_pool_offset = align_up(atom_pool_offset + atom_pool_bytes, ALIGN_BYTES);
        let color_array_bytes = self.color_x.len() * std::mem::size_of::<f32>();
        let color_pool_bytes = 5 * color_array_bytes;

        let color_type_offset = align_up(color_pool_offset + color_pool_bytes, ALIGN_BYTES);
        let names_offset = align_up(color_type_offset + self.color_type.len(), ALIGN_BYTES);

        let mut flags = 0u32;
        if self.params.radii_mode == RadiiMode::UniformCarbon {
            flags |= 1;
        }
        if self.params.include_hydrogens {
            flags |= 2;
        }

        let header = ProdbHeader {
            magic: PRODB_MAGIC,
            version: PRODB_VERSION,
            flags,
            num_conformers,
            num_molecules,
            records_offset: records_offset as u64,
            atom_pool_offset: atom_pool_offset as u64,
            total_padded_atoms,
            color_pool_offset: color_pool_offset as u64,
            color_type_offset: color_type_offset as u64,
            total_colors,
            names_offset: names_offset as u64,
            names_len: self.names_buf.len() as u64,
            gaussian_p: self.params.gaussian_p,
            reserved: [0; 3],
        };

        let mut writer = BufWriter::new(File::create(path)?);
        let mut written = 0usize;

        let hdr_bytes = bytemuck::bytes_of(&header);
        writer.write_all(hdr_bytes)?;
        written += hdr_bytes.len();

        write_padding(&mut writer, &mut written, records_offset)?;
        let rec_bytes = cast_slice::<ConformerRecord, u8>(&self.records);
        writer.write_all(rec_bytes)?;
        written += rec_bytes.len();

        write_padding(&mut writer, &mut written, atom_pool_offset)?;
        for arr in [
            &self.atom_x,
            &self.atom_y,
            &self.atom_z,
            &self.atom_alpha,
            &self.atom_amp,
        ] {
            let b = cast_slice::<f32, u8>(arr);
            writer.write_all(b)?;
            written += b.len();
        }

        write_padding(&mut writer, &mut written, color_pool_offset)?;
        for arr in [
            &self.color_x,
            &self.color_y,
            &self.color_z,
            &self.color_alpha,
            &self.color_weight,
        ] {
            let b = cast_slice::<f32, u8>(arr);
            writer.write_all(b)?;
            written += b.len();
        }

        write_padding(&mut writer, &mut written, color_type_offset)?;
        writer.write_all(&self.color_type)?;
        written += self.color_type.len();

        write_padding(&mut writer, &mut written, names_offset)?;
        writer.write_all(&self.names_buf)?;
        written += self.names_buf.len();

        writer.flush()?;

        let total_atoms: u64 = self.records.iter().map(|r| r.num_atoms as u64).sum();
        let denom = num_conformers.max(1) as f64;
        Ok(ProdbStats {
            version: PRODB_VERSION,
            num_conformers,
            num_molecules,
            total_atoms,
            total_padded_atoms,
            total_colors,
            avg_atoms_per_conf: total_atoms as f64 / denom,
            avg_colors_per_conf: total_colors as f64 / denom,
            file_size_bytes: written as u64,
            radii_mode: self.params.radii_mode,
            gaussian_p: self.params.gaussian_p,
        })
    }
}

#[inline]
const fn align_up(val: usize, align: usize) -> usize {
    (val + align - 1) & !(align - 1)
}

fn write_padding<W: Write>(writer: &mut W, written: &mut usize, target: usize) -> Result<()> {
    if target > *written {
        let pad = target - *written;
        const ZEROS: [u8; 32] = [0u8; 32];
        let mut rem = pad;
        while rem > 0 {
            let chunk = rem.min(ZEROS.len());
            writer.write_all(&ZEROS[..chunk])?;
            rem -= chunk;
        }
        *written = target;
    }
    Ok(())
}

/// Memory-mapped, zero-copy `.prodb` conformer store.
pub struct ProdbStore {
    mmap: Mmap,
    header: ProdbHeader,
}

impl ProdbStore {
    /// Opens an existing `.prodb` file via OS memory mapping (`mmap`) and validates all bounds.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path)?;
        // SAFETY: Read-only mapping of an immutable database file; all slice bounds are validated below.
        let mmap = unsafe { Mmap::map(&file)? };

        let hdr_len = std::mem::size_of::<ProdbHeader>();
        if mmap.len() < hdr_len {
            return Err(PandaRocsError::InvalidDatabase(
                "file is smaller than .prodb header".into(),
            ));
        }

        let header: ProdbHeader = *from_bytes(&mmap[..hdr_len]);
        if header.magic != PRODB_MAGIC {
            return Err(PandaRocsError::InvalidDatabase(
                "invalid magic bytes (expected PRODB001)".into(),
            ));
        }
        if header.version != PRODB_VERSION {
            return Err(PandaRocsError::InvalidDatabase(format!(
                "unsupported .prodb version {}",
                header.version
            )));
        }

        // Validate section bounds and alignment
        let rec_start = header.records_offset as usize;
        let rec_bytes = (header.num_conformers as usize)
            .checked_mul(std::mem::size_of::<ConformerRecord>())
            .ok_or_else(|| PandaRocsError::InvalidDatabase("record table size overflow".into()))?;
        let atom_start = header.atom_pool_offset as usize;
        let atom_arr_bytes = (header.total_padded_atoms as usize)
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| PandaRocsError::InvalidDatabase("atom pool size overflow".into()))?;
        let color_start = header.color_pool_offset as usize;
        let color_arr_bytes = (header.total_colors as usize)
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| PandaRocsError::InvalidDatabase("color pool size overflow".into()))?;
        let ctype_start = header.color_type_offset as usize;
        let names_start = header.names_offset as usize;
        let names_len = header.names_len as usize;

        if rec_start + rec_bytes > mmap.len()
            || atom_start + 5 * atom_arr_bytes > mmap.len()
            || color_start + 5 * color_arr_bytes > mmap.len()
            || ctype_start + header.total_colors as usize > mmap.len()
            || names_start + names_len > mmap.len()
        {
            return Err(PandaRocsError::InvalidDatabase(
                "truncated .prodb file: section exceeds file length".into(),
            ));
        }

        Ok(Self { mmap, header })
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.header.num_conformers as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn header(&self) -> &ProdbHeader {
        &self.header
    }

    #[inline]
    pub fn records(&self) -> &[ConformerRecord] {
        let start = self.header.records_offset as usize;
        let bytes = self.len() * std::mem::size_of::<ConformerRecord>();
        cast_slice(&self.mmap[start..start + bytes])
    }

    #[inline]
    #[allow(clippy::type_complexity)]
    fn atom_pool(&self) -> (&[f32], &[f32], &[f32], &[f32], &[f32]) {
        let n = self.header.total_padded_atoms as usize;
        let stride = n * std::mem::size_of::<f32>();
        let base = self.header.atom_pool_offset as usize;
        let x = cast_slice(&self.mmap[base..base + stride]);
        let y = cast_slice(&self.mmap[base + stride..base + 2 * stride]);
        let z = cast_slice(&self.mmap[base + 2 * stride..base + 3 * stride]);
        let a = cast_slice(&self.mmap[base + 3 * stride..base + 4 * stride]);
        let p = cast_slice(&self.mmap[base + 4 * stride..base + 5 * stride]);
        (x, y, z, a, p)
    }

    #[inline]
    #[allow(clippy::type_complexity)]
    fn color_pool(&self) -> (&[f32], &[f32], &[f32], &[f32], &[f32], &[u8]) {
        let n = self.header.total_colors as usize;
        let stride = n * std::mem::size_of::<f32>();
        let base = self.header.color_pool_offset as usize;
        let x = cast_slice(&self.mmap[base..base + stride]);
        let y = cast_slice(&self.mmap[base + stride..base + 2 * stride]);
        let z = cast_slice(&self.mmap[base + 2 * stride..base + 3 * stride]);
        let a = cast_slice(&self.mmap[base + 3 * stride..base + 4 * stride]);
        let w = cast_slice(&self.mmap[base + 4 * stride..base + 5 * stride]);
        let t_base = self.header.color_type_offset as usize;
        let t = &self.mmap[t_base..t_base + n];
        (x, y, z, a, w, t)
    }

    /// Returns a zero-copy `ConformerView` directly into the memory-mapped database.
    #[inline]
    pub fn conformer_view(&self, index: usize) -> ConformerView<'_> {
        let rec = &self.records()[index];
        let (ax, ay, az, aa, ap) = self.atom_pool();
        let a0 = rec.atom_offset as usize;
        let a1 = a0 + rec.padded_atoms as usize;

        let (cx, cy, cz, ca, cw, ct) = self.color_pool();
        let c0 = rec.color_offset as usize;
        let c1 = c0 + rec.num_colors as usize;

        ConformerView {
            num_atoms: rec.num_atoms as usize,
            padded_atoms: rec.padded_atoms as usize,
            atom_x: &ax[a0..a1],
            atom_y: &ay[a0..a1],
            atom_z: &az[a0..a1],
            atom_alpha: &aa[a0..a1],
            atom_amp: &ap[a0..a1],
            num_colors: rec.num_colors as usize,
            color_x: &cx[c0..c1],
            color_y: &cy[c0..c1],
            color_z: &cz[c0..c1],
            color_alpha: &ca[c0..c1],
            color_weight: &cw[c0..c1],
            color_type: &ct[c0..c1],
            self_shape_overlap: rec.self_shape_overlap,
            self_color_overlap: rec.self_color_overlap,
        }
    }

    /// Returns the conformer name string slice directly from mmap.
    #[inline]
    pub fn conformer_name(&self, index: usize) -> &str {
        let rec = &self.records()[index];
        let base = self.header.names_offset as usize + rec.name_offset as usize;
        let len = rec.name_len as usize;
        std::str::from_utf8(&self.mmap[base..base + len]).unwrap_or("unknown")
    }

    /// Returns the base molecule name string slice directly from mmap.
    #[inline]
    pub fn molecule_name(&self, index: usize) -> &str {
        let rec = &self.records()[index];
        let base = self.header.names_offset as usize + rec.mol_name_offset as usize;
        let len = rec.mol_name_len as usize;
        std::str::from_utf8(&self.mmap[base..base + len]).unwrap_or("unknown")
    }

    /// Returns the original-to-canonical transform stored for a conformer.
    #[inline]
    pub fn orig_to_canonical(&self, index: usize) -> RigidTransform {
        let rec = &self.records()[index];
        RigidTransform {
            quat: rec.orig_to_can_quat,
            trans: rec.orig_to_can_trans,
        }
    }

    /// Computes summary statistics for the database.
    pub fn stats(&self) -> ProdbStats {
        let total_atoms: u64 = self.records().iter().map(|r| r.num_atoms as u64).sum();
        let denom = self.header.num_conformers.max(1) as f64;
        let radii_mode = if self.header.flags & 1 != 0 {
            RadiiMode::UniformCarbon
        } else {
            RadiiMode::Bondi
        };
        ProdbStats {
            version: self.header.version,
            num_conformers: self.header.num_conformers,
            num_molecules: self.header.num_molecules,
            total_atoms,
            total_padded_atoms: self.header.total_padded_atoms,
            total_colors: self.header.total_colors,
            avg_atoms_per_conf: total_atoms as f64 / denom,
            avg_colors_per_conf: self.header.total_colors as f64 / denom,
            file_size_bytes: self.mmap.len() as u64,
            radii_mode,
            gaussian_p: self.header.gaussian_p,
        }
    }
}
