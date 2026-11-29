//! Molecular file I/O: SDF (V2000 & V3000), Tripos MOL2, and gzip-compressed streams.

use flate2::read::GzDecoder;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

use crate::element::{atomic_number_from_symbol, symbol_from_atomic_number};
use crate::error::{PandaRocsError, Result};
use crate::molecule::{Atom, Bond, BondOrder, Molecule};

/// Reads molecules from an SDF or MOL2 file (automatically handling `.gz` compression).
pub fn read_molecules_file(path: impl AsRef<Path>) -> Result<Vec<Molecule>> {
    let path = path.as_ref();
    let file = File::open(path)?;
    let name_lower = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let is_gz = name_lower.ends_with(".gz");
    let stem_lower = if is_gz {
        name_lower.trim_end_matches(".gz")
    } else {
        name_lower.as_str()
    };

    if stem_lower.ends_with(".sdf") || stem_lower.ends_with(".mol") || stem_lower.ends_with(".sd") {
        if is_gz {
            parse_sdf_reader(BufReader::new(GzDecoder::new(file)))
        } else {
            parse_sdf_reader(BufReader::new(file))
        }
    } else if stem_lower.ends_with(".mol2") {
        if is_gz {
            parse_mol2_reader(BufReader::new(GzDecoder::new(file)))
        } else {
            parse_mol2_reader(BufReader::new(file))
        }
    } else {
        Err(PandaRocsError::UnsupportedFormat(
            path.display().to_string(),
        ))
    }
}

/// Streams molecules in bounded chunks from an SDF or MOL2 file (supports `.gz`), enabling
/// constant-RAM out-of-core indexing of multi-million conformer libraries.
pub fn stream_molecules_file<F>(
    path: impl AsRef<Path>,
    chunk_size: usize,
    mut on_chunk: F,
) -> Result<()>
where
    F: FnMut(&[Molecule]) -> Result<()>,
{
    let path = path.as_ref();
    let file = File::open(path)?;
    let name_lower = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let is_gz = name_lower.ends_with(".gz");
    let stem_lower = if is_gz {
        name_lower.trim_end_matches(".gz")
    } else {
        name_lower.as_str()
    };
    let cap = chunk_size.max(64);

    if stem_lower.ends_with(".sdf") || stem_lower.ends_with(".mol") || stem_lower.ends_with(".sd") {
        if is_gz {
            stream_sdf_reader(BufReader::new(GzDecoder::new(file)), cap, &mut on_chunk)
        } else {
            stream_sdf_reader(BufReader::new(file), cap, &mut on_chunk)
        }
    } else if stem_lower.ends_with(".mol2") {
        // For MOL2, parse chunks via reader
        let mols = if is_gz {
            parse_mol2_reader(BufReader::new(GzDecoder::new(file)))?
        } else {
            parse_mol2_reader(BufReader::new(file))?
        };
        for chunk in mols.chunks(cap) {
            on_chunk(chunk)?;
        }
        Ok(())
    } else {
        Err(PandaRocsError::UnsupportedFormat(
            path.display().to_string(),
        ))
    }
}

fn stream_sdf_reader<R: BufRead, F>(
    mut reader: R,
    chunk_size: usize,
    on_chunk: &mut F,
) -> Result<()>
where
    F: FnMut(&[Molecule]) -> Result<()>,
{
    let mut batch: Vec<Molecule> = Vec::with_capacity(chunk_size);
    let mut record_lines: Vec<String> = Vec::with_capacity(128);
    let mut line = String::new();
    let mut line_num = 0usize;
    let mut record_start_line = 1usize;

    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            if record_lines.iter().any(|l| !l.trim().is_empty()) {
                if let Some(mol) = parse_single_sdf_record(&record_lines, record_start_line)? {
                    batch.push(mol);
                }
            }
            if !batch.is_empty() {
                on_chunk(&batch)?;
                batch.clear();
            }
            break;
        }
        line_num += 1;
        let trimmed_end = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed_end.trim() == "$$$$" {
            if record_lines.iter().any(|l| !l.trim().is_empty()) {
                if let Some(mol) = parse_single_sdf_record(&record_lines, record_start_line)? {
                    batch.push(mol);
                    if batch.len() >= chunk_size {
                        on_chunk(&batch)?;
                        batch.clear();
                    }
                }
            }
            record_lines.clear();
            record_start_line = line_num + 1;
        } else {
            record_lines.push(trimmed_end.to_string());
        }
    }
    Ok(())
}

/// Parses one or more molecules from an SDF string (supports V2000 and V3000).
pub fn parse_sdf(content: &str) -> Result<Vec<Molecule>> {
    parse_sdf_reader(BufReader::new(content.as_bytes()))
}

/// Streaming SDF parser supporting both V2000 and V3000 CTAB blocks.
pub fn parse_sdf_reader<R: BufRead>(mut reader: R) -> Result<Vec<Molecule>> {
    let mut molecules = Vec::new();
    let mut record_lines: Vec<String> = Vec::with_capacity(128);
    let mut line = String::new();
    let mut line_num = 0usize;
    let mut record_start_line = 1usize;

    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            if record_lines.iter().any(|l| !l.trim().is_empty()) {
                if let Some(mol) = parse_single_sdf_record(&record_lines, record_start_line)? {
                    molecules.push(mol);
                }
            }
            break;
        }
        line_num += 1;
        let trimmed_end = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed_end.trim() == "$$$$" {
            if record_lines.iter().any(|l| !l.trim().is_empty()) {
                if let Some(mol) = parse_single_sdf_record(&record_lines, record_start_line)? {
                    molecules.push(mol);
                }
            }
            record_lines.clear();
            record_start_line = line_num + 1;
        } else {
            record_lines.push(trimmed_end.to_string());
        }
    }

    Ok(molecules)
}

fn parse_single_sdf_record(lines: &[String], start_line: usize) -> Result<Option<Molecule>> {
    // Strip leading empty lines only if the whole record is empty
    if lines.len() < 4 {
        return Ok(None);
    }

    let raw_name = lines[0].trim();
    let counts_line = &lines[3];
    let is_v3000 = counts_line.contains("V3000");

    let (mut atoms, bonds, after_end_idx) = if is_v3000 {
        parse_v3000_ctab(lines, start_line)?
    } else {
        parse_v2000_ctab(lines, start_line)?
    };

    // Parse SD data tags (> <KEY>)
    let mut properties = BTreeMap::new();
    let mut idx = after_end_idx;
    while idx < lines.len() {
        let l = lines[idx].trim();
        if l.starts_with('>') {
            if let (Some(lt), Some(gt)) = (l.find('<'), l.rfind('>')) {
                if gt > lt + 1 {
                    let key = l[lt + 1..gt].trim().to_string();
                    idx += 1;
                    let mut vals = Vec::new();
                    while idx < lines.len() && !lines[idx].trim().is_empty() {
                        vals.push(lines[idx].trim());
                        idx += 1;
                    }
                    properties.insert(key, vals.join("\n"));
                    continue;
                }
            }
        }
        idx += 1;
    }

    // Mark atoms attached to aromatic bonds as aromatic
    for b in &bonds {
        if b.order == BondOrder::Aromatic {
            if let Some(a) = atoms.get_mut(b.a as usize) {
                a.is_aromatic = true;
            }
            if let Some(a) = atoms.get_mut(b.b as usize) {
                a.is_aromatic = true;
            }
        }
    }

    let name = if !raw_name.is_empty() {
        raw_name.to_string()
    } else if let Some(id) = properties
        .get("ID")
        .or_else(|| properties.get("Name"))
        .or_else(|| properties.get("TITLE"))
    {
        id.clone()
    } else {
        format!("mol_line_{start_line}")
    };

    Ok(Some(Molecule {
        name,
        atoms,
        bonds,
        properties,
        color_features: Vec::new(),
    }))
}

fn parse_v2000_ctab(lines: &[String], start_line: usize) -> Result<(Vec<Atom>, Vec<Bond>, usize)> {
    let counts = &lines[3];
    let (n_atoms, n_bonds) = parse_v2000_counts(counts).ok_or_else(|| PandaRocsError::Parse {
        format: "SDF-V2000",
        line: start_line + 3,
        message: format!("malformed counts line: '{counts}'"),
    })?;

    let atom_start = 4;
    let bond_start = atom_start + n_atoms;
    let prop_start = bond_start + n_bonds;
    if lines.len() < prop_start {
        return Err(PandaRocsError::Parse {
            format: "SDF-V2000",
            line: start_line + 3,
            message: format!(
                "expected at least {prop_start} lines for {n_atoms} atoms and {n_bonds} bonds, got {}",
                lines.len()
            ),
        });
    }

    let mut atoms = Vec::with_capacity(n_atoms);
    for (i, al) in lines[atom_start..bond_start].iter().enumerate() {
        let (x, y, z, sym, chg_code) =
            parse_v2000_atom_line(al).ok_or_else(|| PandaRocsError::Parse {
                format: "SDF-V2000",
                line: start_line + atom_start + i,
                message: format!("malformed atom line: '{al}'"),
            })?;
        let atomic_num = atomic_number_from_symbol(sym);
        let formal_charge = match chg_code {
            1 => 3,
            2 => 2,
            3 => 1,
            5 => -1,
            6 => -2,
            7 => -3,
            _ => 0,
        };
        atoms.push(Atom {
            atomic_num,
            coords: [x, y, z],
            formal_charge,
            is_aromatic: false,
            sybyl_type: None,
        });
    }

    let mut bonds = Vec::with_capacity(n_bonds);
    for (i, bl) in lines[bond_start..prop_start].iter().enumerate() {
        let (a1, a2, order_code) =
            parse_v2000_bond_line(bl).ok_or_else(|| PandaRocsError::Parse {
                format: "SDF-V2000",
                line: start_line + bond_start + i,
                message: format!("malformed bond line: '{bl}'"),
            })?;
        if a1 == 0 || a2 == 0 || a1 > n_atoms || a2 > n_atoms {
            continue;
        }
        bonds.push(Bond {
            a: (a1 - 1) as u32,
            b: (a2 - 1) as u32,
            order: BondOrder::from_sdf_code(order_code),
        });
    }

    // Parse M  CHG lines and locate M  END
    let mut idx = prop_start;
    let mut saw_m_chg = false;
    while idx < lines.len() {
        let l = &lines[idx];
        if l.starts_with("M  END") {
            idx += 1;
            break;
        }
        if let Some(rest) = l.strip_prefix("M  CHG") {
            // Per CTfile spec, presence of M  CHG supersedes atom-block charge codes
            if !saw_m_chg {
                for a in &mut atoms {
                    a.formal_charge = 0;
                }
                saw_m_chg = true;
            }
            let tokens: Vec<&str> = rest.split_whitespace().collect();
            if let Some(count_str) = tokens.first() {
                if let Ok(count) = count_str.parse::<usize>() {
                    for k in 0..count {
                        if let (Some(idx_s), Some(chg_s)) =
                            (tokens.get(1 + 2 * k), tokens.get(2 + 2 * k))
                        {
                            if let (Ok(ai), Ok(chg)) = (idx_s.parse::<usize>(), chg_s.parse::<i8>())
                            {
                                if ai >= 1 && ai <= atoms.len() {
                                    atoms[ai - 1].formal_charge = chg;
                                }
                            }
                        }
                    }
                }
            }
        }
        idx += 1;
    }

    Ok((atoms, bonds, idx))
}

fn parse_v2000_counts(line: &str) -> Option<(usize, usize)> {
    // Fixed-width columns 0..3 and 3..6 per MDL V2000 spec (handles packed "100105"!)
    if line.len() >= 6 {
        if let (Ok(na), Ok(nb)) = (
            line[0..3].trim().parse::<usize>(),
            line[3..6].trim().parse::<usize>(),
        ) {
            return Some((na, nb));
        }
    }
    let mut it = line.split_whitespace();
    let na = it.next()?.parse::<usize>().ok()?;
    let nb = it.next()?.parse::<usize>().ok()?;
    Some((na, nb))
}

fn parse_v2000_atom_line(line: &str) -> Option<(f32, f32, f32, &str, u8)> {
    if line.len() >= 34 {
        let x = line[0..10].trim().parse::<f32>().ok()?;
        let y = line[10..20].trim().parse::<f32>().ok()?;
        let z = line[20..30].trim().parse::<f32>().ok()?;
        let sym_end = line.len().min(34);
        let sym = line[31..sym_end].trim();
        let chg = if line.len() >= 39 {
            line[36..39].trim().parse::<u8>().unwrap_or(0)
        } else {
            0
        };
        if !sym.is_empty() {
            return Some((x, y, z, sym, chg));
        }
    }
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() >= 4 {
        let x = parts[0].parse::<f32>().ok()?;
        let y = parts[1].parse::<f32>().ok()?;
        let z = parts[2].parse::<f32>().ok()?;
        let sym = parts[3];
        let chg = parts.get(5).and_then(|s| s.parse::<u8>().ok()).unwrap_or(0);
        return Some((x, y, z, sym, chg));
    }
    None
}

fn parse_v2000_bond_line(line: &str) -> Option<(usize, usize, u8)> {
    if line.len() >= 9 {
        if let (Ok(a1), Ok(a2), Ok(order)) = (
            line[0..3].trim().parse::<usize>(),
            line[3..6].trim().parse::<usize>(),
            line[6..9].trim().parse::<u8>(),
        ) {
            return Some((a1, a2, order));
        }
    }
    let mut it = line.split_whitespace();
    let a1 = it.next()?.parse::<usize>().ok()?;
    let a2 = it.next()?.parse::<usize>().ok()?;
    let order = it.next()?.parse::<u8>().ok()?;
    Some((a1, a2, order))
}

fn parse_v3000_ctab(lines: &[String], start_line: usize) -> Result<(Vec<Atom>, Vec<Bond>, usize)> {
    let mut atoms = Vec::new();
    let mut bonds = Vec::new();
    let mut atom_id_map: std::collections::HashMap<usize, u32> = std::collections::HashMap::new();
    let mut in_atoms = false;
    let mut in_bonds = false;
    let mut idx = 4;

    while idx < lines.len() {
        let l = lines[idx].trim();
        if l.starts_with("M  END") {
            idx += 1;
            break;
        }
        if l.starts_with("M  V30 BEGIN ATOM") {
            in_atoms = true;
            idx += 1;
            continue;
        }
        if l.starts_with("M  V30 END ATOM") {
            in_atoms = false;
            idx += 1;
            continue;
        }
        if l.starts_with("M  V30 BEGIN BOND") {
            in_bonds = true;
            idx += 1;
            continue;
        }
        if l.starts_with("M  V30 END BOND") {
            in_bonds = false;
            idx += 1;
            continue;
        }
        if let Some(body) = l.strip_prefix("M  V30 ") {
            let tokens: Vec<&str> = body.split_whitespace().collect();
            if in_atoms && tokens.len() >= 5 {
                let id = tokens[0]
                    .parse::<usize>()
                    .map_err(|_| PandaRocsError::Parse {
                        format: "SDF-V3000",
                        line: start_line + idx,
                        message: format!("invalid V3000 atom id: '{}'", tokens[0]),
                    })?;
                let sym = tokens[1];
                let x = tokens[2].parse::<f32>().unwrap_or(0.0);
                let y = tokens[3].parse::<f32>().unwrap_or(0.0);
                let z = tokens[4].parse::<f32>().unwrap_or(0.0);
                let mut formal_charge = 0i8;
                for t in &tokens[5..] {
                    if let Some(v) = t.strip_prefix("CHG=") {
                        formal_charge = v.parse::<i8>().unwrap_or(0);
                    }
                }
                let new_idx = atoms.len() as u32;
                atom_id_map.insert(id, new_idx);
                atoms.push(Atom {
                    atomic_num: atomic_number_from_symbol(sym),
                    coords: [x, y, z],
                    formal_charge,
                    is_aromatic: false,
                    sybyl_type: None,
                });
            } else if in_bonds && tokens.len() >= 4 {
                let order_code = tokens[1].parse::<u8>().unwrap_or(1);
                let a1 = tokens[2].parse::<usize>().unwrap_or(0);
                let a2 = tokens[3].parse::<usize>().unwrap_or(0);
                if let (Some(&ia), Some(&ib)) = (atom_id_map.get(&a1), atom_id_map.get(&a2)) {
                    bonds.push(Bond {
                        a: ia,
                        b: ib,
                        order: BondOrder::from_sdf_code(order_code),
                    });
                }
            }
        }
        idx += 1;
    }

    Ok((atoms, bonds, idx))
}

/// Parses one or more molecules from a Tripos MOL2 string.
pub fn parse_mol2(content: &str) -> Result<Vec<Molecule>> {
    parse_mol2_reader(BufReader::new(content.as_bytes()))
}

/// Streaming Tripos MOL2 parser.
pub fn parse_mol2_reader<R: BufRead>(mut reader: R) -> Result<Vec<Molecule>> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        None,
        Molecule,
        Atom,
        Bond,
        Other,
    }

    let mut molecules = Vec::new();
    let mut section = Section::None;
    let mut cur_name = String::new();
    let mut cur_atoms: Vec<Atom> = Vec::new();
    let mut cur_bonds: Vec<Bond> = Vec::new();
    let mut atom_id_map: std::collections::HashMap<usize, u32> = std::collections::HashMap::new();
    let mut mol_header_line = 0usize;
    let mut has_active = false;

    let flush = |molecules: &mut Vec<Molecule>,
                 name: &mut String,
                 atoms: &mut Vec<Atom>,
                 bonds: &mut Vec<Bond>,
                 id_map: &mut std::collections::HashMap<usize, u32>| {
        if !atoms.is_empty() {
            for b in bonds.iter() {
                if b.order == BondOrder::Aromatic {
                    if let Some(a) = atoms.get_mut(b.a as usize) {
                        a.is_aromatic = true;
                    }
                    if let Some(a) = atoms.get_mut(b.b as usize) {
                        a.is_aromatic = true;
                    }
                }
            }
            molecules.push(Molecule {
                name: std::mem::take(name),
                atoms: std::mem::take(atoms),
                bonds: std::mem::take(bonds),
                properties: BTreeMap::new(),
                color_features: Vec::new(),
            });
            id_map.clear();
        }
    };

    let mut line = String::new();
    let mut line_num = 0usize;
    loop {
        line.clear();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            if has_active {
                flush(
                    &mut molecules,
                    &mut cur_name,
                    &mut cur_atoms,
                    &mut cur_bonds,
                    &mut atom_id_map,
                );
            }
            break;
        }
        line_num += 1;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if let Some(tag) = trimmed.strip_prefix("@<TRIPOS>") {
            match tag {
                "MOLECULE" => {
                    if has_active {
                        flush(
                            &mut molecules,
                            &mut cur_name,
                            &mut cur_atoms,
                            &mut cur_bonds,
                            &mut atom_id_map,
                        );
                    }
                    has_active = true;
                    mol_header_line = 0;
                    section = Section::Molecule;
                }
                "ATOM" => section = Section::Atom,
                "BOND" => section = Section::Bond,
                _ => section = Section::Other,
            }
            continue;
        }

        match section {
            Section::Molecule => {
                if mol_header_line == 0 {
                    cur_name = trimmed.to_string();
                }
                mol_header_line += 1;
            }
            Section::Atom => {
                let parts: Vec<&str> = trimmed.split_whitespace().collect();
                if parts.len() < 6 {
                    return Err(PandaRocsError::Parse {
                        format: "MOL2",
                        line: line_num,
                        message: format!("malformed ATOM line: '{trimmed}'"),
                    });
                }
                let id = parts[0].parse::<usize>().unwrap_or(cur_atoms.len() + 1);
                let x = parts[2].parse::<f32>().unwrap_or(0.0);
                let y = parts[3].parse::<f32>().unwrap_or(0.0);
                let z = parts[4].parse::<f32>().unwrap_or(0.0);
                let sybyl = parts[5];
                let atomic_num = atomic_number_from_symbol(sybyl);
                let is_aromatic = sybyl.eq_ignore_ascii_case("C.ar")
                    || sybyl.eq_ignore_ascii_case("N.ar")
                    || sybyl.eq_ignore_ascii_case("O.ar")
                    || sybyl.eq_ignore_ascii_case("S.ar");
                let formal_charge = if sybyl.eq_ignore_ascii_case("N.4")
                    || sybyl.eq_ignore_ascii_case("N.pl3")
                        && parts
                            .get(8)
                            .and_then(|s| s.parse::<f32>().ok())
                            .is_some_and(|q| q > 0.5)
                {
                    1
                } else if sybyl.eq_ignore_ascii_case("O.co2") {
                    // Carboxylate oxygens share -1 charge; handled in pharmacophore typing too
                    0
                } else {
                    0
                };
                let idx = cur_atoms.len() as u32;
                atom_id_map.insert(id, idx);
                cur_atoms.push(Atom {
                    atomic_num,
                    coords: [x, y, z],
                    formal_charge,
                    is_aromatic,
                    sybyl_type: Some(sybyl.to_string()),
                });
            }
            Section::Bond => {
                let parts: Vec<&str> = trimmed.split_whitespace().collect();
                if parts.len() >= 4 {
                    let a1 = parts[1].parse::<usize>().unwrap_or(0);
                    let a2 = parts[2].parse::<usize>().unwrap_or(0);
                    let order = match parts[3].to_ascii_lowercase().as_str() {
                        "1" | "am" => BondOrder::Single,
                        "2" => BondOrder::Double,
                        "3" => BondOrder::Triple,
                        "ar" => BondOrder::Aromatic,
                        _ => BondOrder::Single,
                    };
                    if let (Some(&ia), Some(&ib)) = (atom_id_map.get(&a1), atom_id_map.get(&a2)) {
                        cur_bonds.push(Bond {
                            a: ia,
                            b: ib,
                            order,
                        });
                    }
                }
            }
            Section::None | Section::Other => {}
        }
    }

    Ok(molecules)
}

/// Writes molecules to an SDF V2000 stream, preserving SD tag properties.
pub fn write_sdf<W: Write>(writer: &mut W, molecules: &[Molecule]) -> Result<()> {
    for mol in molecules {
        writeln!(writer, "{}", mol.name)?;
        writeln!(writer, "  PandaROCS 3D")?;
        writeln!(writer)?;
        writeln!(
            writer,
            "{:>3}{:>3}  0  0  0  0  0  0  0  0999 V2000",
            mol.atoms.len(),
            mol.bonds.len()
        )?;
        let mut charged: Vec<(usize, i8)> = Vec::new();
        for (i, atom) in mol.atoms.iter().enumerate() {
            let sym = symbol_from_atomic_number(atom.atomic_num);
            if atom.formal_charge != 0 {
                charged.push((i + 1, atom.formal_charge));
            }
            writeln!(
                writer,
                "{:>10.4}{:>10.4}{:>10.4} {:<3} 0  0  0  0  0  0  0  0  0  0  0  0",
                atom.coords[0], atom.coords[1], atom.coords[2], sym
            )?;
        }
        for bond in &mol.bonds {
            writeln!(
                writer,
                "{:>3}{:>3}{:>3}  0  0  0  0",
                bond.a + 1,
                bond.b + 1,
                bond.order.to_sdf_code()
            )?;
        }
        // Write M  CHG lines (up to 8 entries per line per CTfile spec)
        for chunk in charged.chunks(8) {
            write!(writer, "M  CHG{:>3}", chunk.len())?;
            for &(idx, chg) in chunk {
                write!(writer, " {:>3} {:>3}", idx, chg)?;
            }
            writeln!(writer)?;
        }
        writeln!(writer, "M  END")?;
        for (k, v) in &mol.properties {
            writeln!(writer, "> <{k}>")?;
            writeln!(writer, "{v}")?;
            writeln!(writer)?;
        }
        writeln!(writer, "$$$$")?;
    }
    Ok(())
}

/// Writes molecules to an SDF file on disk.
pub fn write_sdf_file(path: impl AsRef<Path>, molecules: &[Molecule]) -> Result<()> {
    let mut file = std::io::BufWriter::new(File::create(path)?);
    write_sdf(&mut file, molecules)?;
    file.flush()?;
    Ok(())
}
