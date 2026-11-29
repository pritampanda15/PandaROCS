//! Periodic table constants and Bondi / Grant-Pickup van der Waals radii.

/// Returns atomic number from an element symbol (case-insensitive, handles SYBYL prefixes like "C.ar").
pub fn atomic_number_from_symbol(sym: &str) -> u8 {
    let base = sym.split('.').next().unwrap_or(sym).trim();
    // Handle symbols with trailing digits or charge annotations
    let clean: String = base
        .chars()
        .take_while(|c| c.is_ascii_alphabetic())
        .collect();
    match clean.to_ascii_lowercase().as_str() {
        "h" | "d" | "t" => 1,
        "he" => 2,
        "li" => 3,
        "be" => 4,
        "b" => 5,
        "c" => 6,
        "n" => 7,
        "o" => 8,
        "f" => 9,
        "ne" => 10,
        "na" => 11,
        "mg" => 12,
        "al" => 13,
        "si" => 14,
        "p" => 15,
        "s" => 16,
        "cl" => 17,
        "ar" => 18,
        "k" => 19,
        "ca" => 20,
        "ti" => 22,
        "v" => 23,
        "cr" => 24,
        "mn" => 25,
        "fe" => 26,
        "co" => 27,
        "ni" => 28,
        "cu" => 29,
        "zn" => 30,
        "ga" => 31,
        "ge" => 32,
        "as" => 33,
        "se" => 34,
        "br" => 35,
        "kr" => 36,
        "mo" => 42,
        "ru" => 44,
        "rh" => 45,
        "pd" => 46,
        "ag" => 47,
        "cd" => 48,
        "sn" => 50,
        "sb" => 51,
        "te" => 52,
        "i" => 53,
        "xe" => 54,
        "pt" => 78,
        "au" => 79,
        "hg" => 80,
        "pb" => 82,
        "bi" => 83,
        _ => 0,
    }
}

/// Returns standard element symbol for an atomic number.
pub fn symbol_from_atomic_number(z: u8) -> &'static str {
    match z {
        1 => "H",
        2 => "He",
        3 => "Li",
        4 => "Be",
        5 => "B",
        6 => "C",
        7 => "N",
        8 => "O",
        9 => "F",
        10 => "Ne",
        11 => "Na",
        12 => "Mg",
        13 => "Al",
        14 => "Si",
        15 => "P",
        16 => "S",
        17 => "Cl",
        18 => "Ar",
        19 => "K",
        20 => "Ca",
        22 => "Ti",
        23 => "V",
        24 => "Cr",
        25 => "Mn",
        26 => "Fe",
        27 => "Co",
        28 => "Ni",
        29 => "Cu",
        30 => "Zn",
        31 => "Ga",
        32 => "Ge",
        33 => "As",
        34 => "Se",
        35 => "Br",
        36 => "Kr",
        42 => "Mo",
        44 => "Ru",
        45 => "Rh",
        46 => "Pd",
        47 => "Ag",
        48 => "Cd",
        50 => "Sn",
        51 => "Sb",
        52 => "Te",
        53 => "I",
        54 => "Xe",
        78 => "Pt",
        79 => "Au",
        80 => "Hg",
        82 => "Pb",
        83 => "Bi",
        _ => "X",
    }
}

/// Bondi van der Waals radius in Angstroms (standard OpenEye ROCS / Grant & Pickup values).
#[inline]
pub fn vdw_radius(z: u8) -> f32 {
    match z {
        1 => 1.20,  // H
        5 => 1.92,  // B
        6 => 1.70,  // C
        7 => 1.55,  // N
        8 => 1.52,  // O
        9 => 1.47,  // F
        14 => 2.10, // Si
        15 => 1.80, // P
        16 => 1.80, // S
        17 => 1.75, // Cl
        33 => 1.85, // As
        34 => 1.90, // Se
        35 => 1.85, // Br
        53 => 1.98, // I
        11 => 2.27, // Na
        12 => 1.73, // Mg
        19 => 2.75, // K
        20 => 2.31, // Ca
        26 => 2.00, // Fe
        29 => 1.40, // Cu
        30 => 1.39, // Zn
        _ => 1.70,  // Carbon default for rare/unknown heavy atoms
    }
}

/// Standard covalent valence for common organic heavy atoms (used for implicit H perception).
#[inline]
pub fn default_organic_valence(z: u8, formal_charge: i8) -> u8 {
    let base: i8 = match z {
        5 => 3,  // B
        6 => 4,  // C
        7 => 3,  // N
        8 => 2,  // O
        9 => 1,  // F
        14 => 4, // Si
        15 => 3, // P (can also be 5, handled separately)
        16 => 2, // S (can also be 4/6, handled separately)
        17 => 1, // Cl
        35 => 1, // Br
        53 => 1, // I
        _ => 0,
    };
    if base == 0 {
        return 0;
    }
    match z {
        6 => (base - formal_charge.abs()).max(0) as u8,
        7 | 15 => (base + formal_charge).max(0) as u8,
        8 | 16 => (base + formal_charge).max(0) as u8,
        9 | 17 | 35 | 53 => (base + formal_charge).max(0) as u8,
        _ => base.max(0) as u8,
    }
}

/// Returns true if the atomic number represents a heavy (non-hydrogen) atom.
#[inline]
pub fn is_heavy(z: u8) -> bool {
    z > 1
}

/// Approximate single-bond covalent radius in Angstroms (used for bond perception when
/// reconstructing 3D poses directly from `.prodb` databases).
#[inline]
pub fn covalent_radius(z: u8) -> f32 {
    match z {
        1 => 0.31,
        5 => 0.84,
        6 => 0.76,
        7 => 0.71,
        8 => 0.66,
        9 => 0.57,
        14 => 1.11,
        15 => 1.07,
        16 => 1.05,
        17 => 1.02,
        35 => 1.20,
        53 => 1.39,
        _ => 0.77,
    }
}
