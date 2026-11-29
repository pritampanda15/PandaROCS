//! Memory-mapped zero-copy binary conformer store (`.prodb` v2, backward-compatible with v1).
//!
//! Stores pre-canonicalized, 32-byte SIMD-aligned Structure-of-Arrays (SoA) atom & pharmacophore
//! pools, heavy-atom element IDs for instant 3D pose reconstruction, and precomputed self-overlaps.
//! Includes `ProdbStreamBuilder` for constant-RAM out-of-core indexing of 100M+ conformers.

use bytemuck::{cast_slice, from_bytes, Pod, Zeroable};
use memmap2::Mmap;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::element::covalent_radius;
use crate::error::{PandaRocsError, Result};
use crate::gaussian::{ConformerRep, ConformerView, RadiiMode, ScoringParams};
use crate::math::RigidTransform;
use crate::molecule::{Atom, Bond, BondOrder, ColorFeature, ColorForceField, ColorType, Molecule};

pub const PRODB_MAGIC: [u8; 8] = *b"PRODB001";
pub const PRODB_VERSION: u32 = 2;
const ALIGN_BYTES: usize = 32;

/// Fixed 128-byte binary header for `.prodb` conformer databases.
/// In v2, `reserved[0]` stores `atom_elem_offset` (offset to `total_padded_atoms` u8 element codes).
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
    /// `reserved[0]` = `atom_elem_offset` (v2+); `reserved[1..3]` = 0.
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

/// In-memory builder for small-to-medium `.prodb` conformer databases.
pub struct ProdbBuilder {
    params: ScoringParams,
    records: Vec<ConformerRecord>,
    mol_id_map: HashMap<String, u32>,
    atom_x: Vec<f32>,
    atom_y: Vec<f32>,
    atom_z: Vec<f32>,
    atom_alpha: Vec<f32>,
    atom_amp: Vec<f32>,
    atom_elem: Vec<u8>,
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
            atom_elem: Vec::new(),
            color_x: Vec::new(),
            color_y: Vec::new(),
            color_z: Vec::new(),
            color_alpha: Vec::new(),
            color_weight: Vec::new(),
            color_type: Vec::new(),
            names_buf: Vec::new(),
        }
    }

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
        self.atom_elem.extend_from_slice(&rep.atom_elem);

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
        let atom_elem_offset = align_up(names_offset + self.names_buf.len(), ALIGN_BYTES);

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
            reserved: [atom_elem_offset as u64, 0, 0],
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

        write_padding(&mut writer, &mut written, atom_elem_offset)?;
        writer.write_all(&self.atom_elem)?;
        written += self.atom_elem.len();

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

/// Out-of-core streaming `.prodb` v2 builder that spills SoA sections to temporary files on disk,
/// enabling indexing of 100M+ conformers with constant bounded RAM.
pub struct ProdbStreamBuilder {
    params: ScoringParams,
    scratch_dir: PathBuf,
    mol_id_map: HashMap<String, u32>,
    num_conformers: u64,
    total_atoms: u64,
    total_padded_atoms: u64,
    total_colors: u64,
    names_len: u64,
    rec_w: BufWriter<File>,
    ax_w: BufWriter<File>,
    ay_w: BufWriter<File>,
    az_w: BufWriter<File>,
    aa_w: BufWriter<File>,
    ap_w: BufWriter<File>,
    ae_w: BufWriter<File>,
    cx_w: BufWriter<File>,
    cy_w: BufWriter<File>,
    cz_w: BufWriter<File>,
    ca_w: BufWriter<File>,
    cw_w: BufWriter<File>,
    ct_w: BufWriter<File>,
    nm_w: BufWriter<File>,
}

impl ProdbStreamBuilder {
    /// Creates a new streaming `.prodb` builder spilling chunks into a temporary directory alongside `output_path`.
    pub fn new(params: ScoringParams, output_path: impl AsRef<Path>) -> Result<Self> {
        let out = output_path.as_ref();
        let parent = out
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let pid = std::process::id();
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let scratch_dir = parent.join(format!(".prodb_tmp_{pid}_{stamp}"));
        std::fs::create_dir_all(&scratch_dir)?;

        let mk = |name: &str| -> Result<BufWriter<File>> {
            let f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .read(true)
                .write(true)
                .open(scratch_dir.join(name))?;
            Ok(BufWriter::with_capacity(256 * 1024, f))
        };

        Ok(Self {
            params,
            rec_w: mk("rec.bin")?,
            ax_w: mk("ax.bin")?,
            ay_w: mk("ay.bin")?,
            az_w: mk("az.bin")?,
            aa_w: mk("aa.bin")?,
            ap_w: mk("ap.bin")?,
            ae_w: mk("ae.bin")?,
            cx_w: mk("cx.bin")?,
            cy_w: mk("cy.bin")?,
            cz_w: mk("cz.bin")?,
            ca_w: mk("ca.bin")?,
            cw_w: mk("cw.bin")?,
            ct_w: mk("ct.bin")?,
            nm_w: mk("nm.bin")?,
            scratch_dir,
            mol_id_map: HashMap::new(),
            num_conformers: 0,
            total_atoms: 0,
            total_padded_atoms: 0,
            total_colors: 0,
            names_len: 0,
        })
    }

    /// Processes a chunk of molecules in parallel via `rayon` and streams them to disk immediately.
    pub fn push_molecules_parallel(&mut self, molecules: &[Molecule]) -> Result<(usize, usize)> {
        let params = &self.params;
        let reps: Vec<Option<ConformerRep>> = molecules
            .par_iter()
            .map(|m| ConformerRep::from_molecule(m, params).ok())
            .collect();

        let mut added = 0usize;
        let mut skipped = 0usize;
        for rep_opt in reps {
            if let Some(rep) = rep_opt {
                self.push_conformer(&rep)?;
                added += 1;
            } else {
                skipped += 1;
            }
        }
        Ok((added, skipped))
    }

    pub fn push_conformer(&mut self, rep: &ConformerRep) -> Result<()> {
        let next_mol_id = self.mol_id_map.len() as u32;
        let mol_id = *self
            .mol_id_map
            .entry(rep.mol_name.clone())
            .or_insert(next_mol_id);

        let atom_offset = self.total_padded_atoms;
        self.ax_w.write_all(cast_slice(&rep.atom_x))?;
        self.ay_w.write_all(cast_slice(&rep.atom_y))?;
        self.az_w.write_all(cast_slice(&rep.atom_z))?;
        self.aa_w.write_all(cast_slice(&rep.atom_alpha))?;
        self.ap_w.write_all(cast_slice(&rep.atom_amp))?;
        self.ae_w.write_all(&rep.atom_elem)?;
        self.total_padded_atoms += rep.atom_x.len() as u64;
        self.total_atoms += rep.num_atoms as u64;

        let color_offset = self.total_colors;
        self.cx_w.write_all(cast_slice(&rep.color_x))?;
        self.cy_w.write_all(cast_slice(&rep.color_y))?;
        self.cz_w.write_all(cast_slice(&rep.color_z))?;
        self.ca_w.write_all(cast_slice(&rep.color_alpha))?;
        self.cw_w.write_all(cast_slice(&rep.color_weight))?;
        self.ct_w.write_all(&rep.color_type)?;
        self.total_colors += rep.color_x.len() as u64;

        let name_offset = self.names_len;
        self.nm_w.write_all(rep.name.as_bytes())?;
        let name_len = rep.name.len() as u32;
        self.names_len += name_len as u64;

        let mol_name_offset = if rep.mol_name == rep.name {
            name_offset
        } else {
            let off = self.names_len;
            self.nm_w.write_all(rep.mol_name.as_bytes())?;
            self.names_len += rep.mol_name.len() as u64;
            off
        };
        let mol_name_len = rep.mol_name.len() as u32;

        let rec = ConformerRecord {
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
        };
        self.rec_w.write_all(bytemuck::bytes_of(&rec))?;
        self.num_conformers += 1;
        Ok(())
    }

    /// Merges spilled SoA sections sequentially into the final 32-byte aligned `.prodb` file
    /// and cleans up the temporary spill directory.
    pub fn finish(self, output_path: impl AsRef<Path>) -> Result<ProdbStats> {
        // Flush all spill writers and recover inner File handles
        let mut rec_f = self.rec_w.into_inner().map_err(|e| e.into_error())?;
        let mut ax_f = self.ax_w.into_inner().map_err(|e| e.into_error())?;
        let mut ay_f = self.ay_w.into_inner().map_err(|e| e.into_error())?;
        let mut az_f = self.az_w.into_inner().map_err(|e| e.into_error())?;
        let mut aa_f = self.aa_w.into_inner().map_err(|e| e.into_error())?;
        let mut ap_f = self.ap_w.into_inner().map_err(|e| e.into_error())?;
        let mut ae_f = self.ae_w.into_inner().map_err(|e| e.into_error())?;
        let mut cx_f = self.cx_w.into_inner().map_err(|e| e.into_error())?;
        let mut cy_f = self.cy_w.into_inner().map_err(|e| e.into_error())?;
        let mut cz_f = self.cz_w.into_inner().map_err(|e| e.into_error())?;
        let mut ca_f = self.ca_w.into_inner().map_err(|e| e.into_error())?;
        let mut cw_f = self.cw_w.into_inner().map_err(|e| e.into_error())?;
        let mut ct_f = self.ct_w.into_inner().map_err(|e| e.into_error())?;
        let mut nm_f = self.nm_w.into_inner().map_err(|e| e.into_error())?;

        let header_size = std::mem::size_of::<ProdbHeader>();
        let records_offset = align_up(header_size, ALIGN_BYTES);
        let records_bytes = (self.num_conformers as usize) * std::mem::size_of::<ConformerRecord>();
        let atom_pool_offset = align_up(records_offset + records_bytes, ALIGN_BYTES);
        let atom_array_bytes = (self.total_padded_atoms as usize) * std::mem::size_of::<f32>();
        let color_pool_offset = align_up(atom_pool_offset + 5 * atom_array_bytes, ALIGN_BYTES);
        let color_array_bytes = (self.total_colors as usize) * std::mem::size_of::<f32>();
        let color_type_offset = align_up(color_pool_offset + 5 * color_array_bytes, ALIGN_BYTES);
        let names_offset = align_up(color_type_offset + self.total_colors as usize, ALIGN_BYTES);
        let atom_elem_offset = align_up(names_offset + self.names_len as usize, ALIGN_BYTES);

        let mut flags = 0u32;
        if self.params.radii_mode == RadiiMode::UniformCarbon {
            flags |= 1;
        }
        if self.params.include_hydrogens {
            flags |= 2;
        }

        let num_molecules = self.mol_id_map.len() as u64;
        let header = ProdbHeader {
            magic: PRODB_MAGIC,
            version: PRODB_VERSION,
            flags,
            num_conformers: self.num_conformers,
            num_molecules,
            records_offset: records_offset as u64,
            atom_pool_offset: atom_pool_offset as u64,
            total_padded_atoms: self.total_padded_atoms,
            color_pool_offset: color_pool_offset as u64,
            color_type_offset: color_type_offset as u64,
            total_colors: self.total_colors,
            names_offset: names_offset as u64,
            names_len: self.names_len,
            gaussian_p: self.params.gaussian_p,
            reserved: [atom_elem_offset as u64, 0, 0],
        };

        let mut writer = BufWriter::with_capacity(1024 * 1024, File::create(output_path)?);
        let mut written = 0usize;

        let hdr_bytes = bytemuck::bytes_of(&header);
        writer.write_all(hdr_bytes)?;
        written += hdr_bytes.len();

        let copy_file =
            |src: &mut File, dst: &mut BufWriter<File>, written: &mut usize| -> Result<()> {
                src.seek(SeekFrom::Start(0))?;
                let n = std::io::copy(src, dst)? as usize;
                *written += n;
                Ok(())
            };

        write_padding(&mut writer, &mut written, records_offset)?;
        copy_file(&mut rec_f, &mut writer, &mut written)?;

        write_padding(&mut writer, &mut written, atom_pool_offset)?;
        for f in [&mut ax_f, &mut ay_f, &mut az_f, &mut aa_f, &mut ap_f] {
            copy_file(f, &mut writer, &mut written)?;
        }

        write_padding(&mut writer, &mut written, color_pool_offset)?;
        for f in [&mut cx_f, &mut cy_f, &mut cz_f, &mut ca_f, &mut cw_f] {
            copy_file(f, &mut writer, &mut written)?;
        }

        write_padding(&mut writer, &mut written, color_type_offset)?;
        copy_file(&mut ct_f, &mut writer, &mut written)?;

        write_padding(&mut writer, &mut written, names_offset)?;
        copy_file(&mut nm_f, &mut writer, &mut written)?;

        write_padding(&mut writer, &mut written, atom_elem_offset)?;
        copy_file(&mut ae_f, &mut writer, &mut written)?;

        writer.flush()?;

        // Explicitly close handles before removing temporary spill directory
        drop((
            rec_f, ax_f, ay_f, az_f, aa_f, ap_f, ae_f, cx_f, cy_f, cz_f, ca_f, cw_f, ct_f, nm_f,
        ));
        let _ = std::fs::remove_dir_all(&self.scratch_dir);

        let denom = self.num_conformers.max(1) as f64;
        Ok(ProdbStats {
            version: PRODB_VERSION,
            num_conformers: self.num_conformers,
            num_molecules,
            total_atoms: self.total_atoms,
            total_padded_atoms: self.total_padded_atoms,
            total_colors: self.total_colors,
            avg_atoms_per_conf: self.total_atoms as f64 / denom,
            avg_colors_per_conf: self.total_colors as f64 / denom,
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

/// Memory-mapped, zero-copy `.prodb` conformer store (supports v1 and v2).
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
        if header.version != 1 && header.version != PRODB_VERSION {
            return Err(PandaRocsError::InvalidDatabase(format!(
                "unsupported .prodb version {}",
                header.version
            )));
        }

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

        if header.version >= 2 {
            let elem_start = header.reserved[0] as usize;
            if elem_start + header.total_padded_atoms as usize > mmap.len() {
                return Err(PandaRocsError::InvalidDatabase(
                    "truncated .prodb v2 file: atom element pool exceeds file length".into(),
                ));
            }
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

    #[inline]
    fn atom_elem_pool(&self) -> Option<&[u8]> {
        if self.header.version < 2 {
            return None;
        }
        let base = self.header.reserved[0] as usize;
        let n = self.header.total_padded_atoms as usize;
        Some(&self.mmap[base..base + n])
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

    /// Reconstructs an aligned 3D `Molecule` (with heavy atoms, inferred covalent bonds, and
    /// aligned pharmacophore color features) directly from the `.prodb` database!
    ///
    /// `orig_transform` is the hit's `ScreenHit::transform` mapping original fit coords -> query coords.
    pub fn reconstruct_aligned_molecule(
        &self,
        index: usize,
        orig_transform: &RigidTransform,
        cff: &ColorForceField,
    ) -> Molecule {
        let rec = &self.records()[index];
        let view = self.conformer_view(index);
        let elem_slice = self.atom_elem_pool().map(|pool| {
            let a0 = rec.atom_offset as usize;
            &pool[a0..a0 + view.num_atoms]
        });

        // Map canonical -> original -> aligned query frame in one composed transform
        let can_to_query = orig_transform.compose(&self.orig_to_canonical(index).inverse());

        let mut atoms = Vec::with_capacity(view.num_atoms);
        for i in 0..view.num_atoms {
            let z = elem_slice
                .and_then(|s| s.get(i).copied())
                .filter(|&e| e > 0)
                .unwrap_or(6);
            let pos = can_to_query.apply([view.atom_x[i], view.atom_y[i], view.atom_z[i]]);
            atoms.push(Atom::new(z, pos));
        }

        // Infer covalent bonds from 3D covalent radii (fast O(N^2) on ~20-50 heavy atoms)
        let mut bonds = Vec::new();
        for i in 0..atoms.len() {
            let ri = covalent_radius(atoms[i].atomic_num);
            for j in (i + 1)..atoms.len() {
                let rj = covalent_radius(atoms[j].atomic_num);
                let dx = atoms[i].coords[0] - atoms[j].coords[0];
                let dy = atoms[i].coords[1] - atoms[j].coords[1];
                let dz = atoms[i].coords[2] - atoms[j].coords[2];
                let d = (dx * dx + dy * dy + dz * dz).sqrt();
                let max_bond = ri + rj + 0.40;
                if d >= 0.45 && d <= max_bond {
                    let order = if d <= ri + rj - 0.17 {
                        BondOrder::Double
                    } else {
                        BondOrder::Single
                    };
                    bonds.push(Bond {
                        a: i as u32,
                        b: j as u32,
                        order,
                    });
                }
            }
        }

        let mut color_features = Vec::with_capacity(view.num_colors);
        for k in 0..view.num_colors {
            if let Some(ct) = ColorType::from_u8(view.color_type[k]) {
                let pos = can_to_query.apply([view.color_x[k], view.color_y[k], view.color_z[k]]);
                color_features.push(ColorFeature {
                    color_type: ct,
                    coords: pos,
                    radius: cff.radii[ct as usize],
                    weight: view.color_weight[k],
                });
            }
        }

        let mut mol = Molecule::new(self.conformer_name(index), atoms, bonds);
        mol.color_features = color_features;
        mol
    }

    #[inline]
    pub fn conformer_name(&self, index: usize) -> &str {
        let rec = &self.records()[index];
        let base = self.header.names_offset as usize + rec.name_offset as usize;
        let len = rec.name_len as usize;
        std::str::from_utf8(&self.mmap[base..base + len]).unwrap_or("unknown")
    }

    #[inline]
    pub fn molecule_name(&self, index: usize) -> &str {
        let rec = &self.records()[index];
        let base = self.header.names_offset as usize + rec.mol_name_offset as usize;
        let len = rec.mol_name_len as usize;
        std::str::from_utf8(&self.mmap[base..base + len]).unwrap_or("unknown")
    }

    #[inline]
    pub fn orig_to_canonical(&self, index: usize) -> RigidTransform {
        let rec = &self.records()[index];
        RigidTransform {
            quat: rec.orig_to_can_quat,
            trans: rec.orig_to_can_trans,
        }
    }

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

/// Ensures `Read` is used cleanly (for future checksum extensions).
#[allow(dead_code)]
fn _assert_read<R: Read>(_r: &R) {}
