//! ROCS Implicit Mills-Dean pharmacophore ("color") feature perception directly from 3D molecular graphs.
//!
//! Assigns six canonical ROCS feature types without external chemistry dependencies:
//! - `Donor` (H-bond donors: N-H, O-H, S-H)
//! - `Acceptor` (H-bond acceptors: lone-pair N, O, carbonyls, aromatic N)
//! - `Cation` (positively charged / basic protonatable centers at pH 7.4)
//! - `Anion` (negatively charged / acidic deprotonatable centers at pH 7.4)
//! - `Hydrophobe` (non-polar hydrophobic atoms/clusters)
//! - `Ring` (aromatic 5- and 6-membered ring centroids)

use std::collections::BTreeSet;

use crate::element::default_organic_valence;
use crate::molecule::{BondOrder, ColorFeature, ColorForceField, ColorType, Molecule};

/// Perceives ROCS-style color features for a molecule using the given `ColorForceField`.
pub fn perceive_color_features(mol: &Molecule, cff: &ColorForceField) -> Vec<ColorFeature> {
    let n = mol.atoms.len();
    if n == 0 {
        return Vec::new();
    }

    // Build adjacency list: adj[i] = Vec<(neighbor_idx, BondOrder)>
    let mut adj: Vec<Vec<(usize, BondOrder)>> = vec![Vec::new(); n];
    for bond in &mol.bonds {
        let a = bond.a as usize;
        let b = bond.b as usize;
        if a < n && b < n && a != b {
            adj[a].push((b, bond.order));
            adj[b].push((a, bond.order));
        }
    }

    // 1. Ring perception (all elementary cycles of size 5 and 6; also 3,4,7 for context)
    let small_rings = find_small_rings(n, &adj, 6);
    let mut in_ring = vec![false; n];
    let mut is_aromatic_atom = vec![false; n];
    let mut aromatic_rings: Vec<Vec<usize>> = Vec::new();
    let mut aliphatic_56_rings: Vec<Vec<usize>> = Vec::new();

    for (i, atom) in mol.atoms.iter().enumerate() {
        if atom.is_aromatic {
            is_aromatic_atom[i] = true;
        }
    }

    for ring in &small_rings {
        for &a in ring {
            in_ring[a] = true;
        }
        if ring.len() == 5 || ring.len() == 6 {
            if is_ring_aromatic(ring, mol, &adj) {
                for &a in ring {
                    is_aromatic_atom[a] = true;
                }
                aromatic_rings.push(ring.clone());
            } else {
                aliphatic_56_rings.push(ring.clone());
            }
        }
    }

    // 2. Compute explicit + implicit hydrogens per atom
    let mut total_h = vec![0u8; n];
    let mut explicit_h = vec![0u8; n];
    for i in 0..n {
        let atom = &mol.atoms[i];
        if atom.atomic_num <= 1 {
            continue;
        }
        let mut h_exp = 0u8;
        let mut twice_bond_sum = 0u16;
        for &(nbr, order) in &adj[i] {
            if mol.atoms[nbr].atomic_num == 1 {
                h_exp = h_exp.saturating_add(1);
            }
            twice_bond_sum += order.twice_order() as u16;
        }
        explicit_h[i] = h_exp;

        // Estimate implicit hydrogens if molecule lacks explicit hydrogens on this atom
        let target_val = match (atom.atomic_num, atom.formal_charge) {
            (6, 0) => 4,
            (7, 0) => {
                // Pyrrole-like aromatic N vs pyridine-like aromatic N
                if is_aromatic_atom[i] && adj[i].len() == 2 && twice_bond_sum == 6 {
                    // Could be pyridine (0 H) or pyrrole (1 H); check SYBYL or explicit H
                    if atom
                        .sybyl_type
                        .as_deref()
                        .is_some_and(|s| s.eq_ignore_ascii_case("N.pl3"))
                    {
                        3
                    } else {
                        // In Kekulized SDF, pyridine has 1 double + 1 single (sum=6), pyrrole has 2 single (sum=4)
                        // If bonds are explicitly Aromatic (sum=6), assume pyridine (0 H) unless explicit H present
                        3
                    }
                } else {
                    3
                }
            }
            (8, 0) => 2,
            (15, 0) => {
                if twice_bond_sum > 6 {
                    5
                } else {
                    3
                }
            }
            (16, 0) => {
                if twice_bond_sum > 8 {
                    6
                } else if twice_bond_sum > 4 {
                    4
                } else {
                    2
                }
            }
            (z, q) => default_organic_valence(z, q),
        };
        let target_twice = (target_val as u16) * 2;
        let implicit_h = if target_twice > twice_bond_sum {
            // Round up for aromatic partial bond sums (3+3 = 6 for aromatic C -> 1 implicit H!)
            (target_twice - twice_bond_sum).div_ceil(2) as u8
        } else {
            0
        };
        // Special check: aromatic nitrogen with two explicit Aromatic bonds (twice_bond_sum == 6) has 0 implicit H
        let implicit_h = if atom.atomic_num == 7
            && atom.formal_charge == 0
            && is_aromatic_atom[i]
            && adj[i]
                .iter()
                .filter(|&&(nb, o)| o == BondOrder::Aromatic && mol.atoms[nb].atomic_num > 1)
                .count()
                == 2
            && adj[i]
                .iter()
                .filter(|&&(nb, _)| mol.atoms[nb].atomic_num > 1)
                .count()
                == 2
        {
            0
        } else {
            implicit_h
        };
        total_h[i] = h_exp.saturating_add(implicit_h);
    }

    let mut features = Vec::new();
    let mut add_feat = |ct: ColorType, coords: [f32; 3]| {
        features.push(ColorFeature {
            color_type: ct,
            coords,
            radius: cff.radii[ct as usize],
            weight: cff.weights[ct as usize],
        });
    };

    // Track atoms that belong to charged/acidic/basic functional groups
    let mut is_carboxylate_o = vec![false; n];
    let mut is_carboxylate_c = vec![false; n];
    let mut is_nitro_n = vec![false; n];
    let mut is_nitro_o = vec![false; n];
    let mut is_amide_n = vec![false; n];
    let mut is_sulfonamide_n = vec![false; n];
    let mut is_aniline_n = vec![false; n];
    let mut is_guanidine_c = vec![false; n];

    // 3. Functional group recognition
    for i in 0..n {
        let z = mol.atoms[i].atomic_num;
        // Carboxylate / carboxylic acid: C(=O)O(H/-)
        if z == 6 {
            let mut dbl_o = Vec::new();
            let mut sng_o = Vec::new();
            let mut o_co2 = Vec::new();
            for &(nbr, ord) in &adj[i] {
                if mol.atoms[nbr].atomic_num == 8 {
                    let is_co2 = mol.atoms[nbr]
                        .sybyl_type
                        .as_deref()
                        .is_some_and(|s| s.eq_ignore_ascii_case("O.co2"));
                    if is_co2 {
                        o_co2.push(nbr);
                    } else if ord == BondOrder::Double || ord == BondOrder::Aromatic {
                        dbl_o.push(nbr);
                    } else if ord == BondOrder::Single {
                        let heavy_deg = heavy_degree(nbr, mol, &adj);
                        if heavy_deg == 1 {
                            sng_o.push(nbr);
                        }
                    }
                }
            }
            if o_co2.len() >= 2 || (!dbl_o.is_empty() && !sng_o.is_empty()) {
                is_carboxylate_c[i] = true;
                for &o in o_co2.iter().chain(dbl_o.iter()).chain(sng_o.iter()) {
                    is_carboxylate_o[o] = true;
                }
            }

            // Guanidinium / amidine carbon: C attached to >= 2 nitrogens, one doubly bonded or resonant
            let n_nbrs: Vec<(usize, BondOrder)> = adj[i]
                .iter()
                .copied()
                .filter(|&(nb, _)| mol.atoms[nb].atomic_num == 7)
                .collect();
            if n_nbrs.len() >= 2
                && !is_aromatic_atom[i]
                && (n_nbrs
                    .iter()
                    .any(|&(_, o)| o == BondOrder::Double || o == BondOrder::Aromatic)
                    || n_nbrs.len() == 3)
                && !adj[i].iter().any(|&(nb, _)| mol.atoms[nb].atomic_num == 8)
            {
                is_guanidine_c[i] = true;
            }
        }

        // Nitro group: N attached to >= 2 terminal oxygens
        if z == 7 {
            let term_o: Vec<usize> = adj[i]
                .iter()
                .filter(|&&(nb, _)| {
                    mol.atoms[nb].atomic_num == 8 && heavy_degree(nb, mol, &adj) == 1
                })
                .map(|&(nb, _)| nb)
                .collect();
            if term_o.len() >= 2 {
                is_nitro_n[i] = true;
                for o in term_o {
                    is_nitro_o[o] = true;
                }
            }
        }
    }

    // Amide, sulfonamide, aniline nitrogen flags
    for i in 0..n {
        if mol.atoms[i].atomic_num == 7 {
            for &(nbr, ord) in &adj[i] {
                if ord == BondOrder::Single {
                    let nz = mol.atoms[nbr].atomic_num;
                    if nz == 6 && has_double_bonded_hetero(nbr, mol, &adj) {
                        is_amide_n[i] = true;
                    }
                    if nz == 16 && has_double_bonded_oxygen(nbr, mol, &adj) {
                        is_sulfonamide_n[i] = true;
                    }
                    if nz == 6 && is_aromatic_atom[nbr] {
                        is_aniline_n[i] = true;
                    }
                }
            }
        }
    }

    // 4. Emit Ring features (aromatic 5- and 6-membered rings; optional aliphatic rings)
    for ring in &aromatic_rings {
        add_feat(ColorType::Ring, centroid(ring, mol));
    }
    if cff.include_aliphatic_rings {
        for ring in &aliphatic_56_rings {
            add_feat(ColorType::Ring, centroid(ring, mol));
        }
    }

    // 5. Emit Anions (carboxylates, sulfonates, phosphates, tetrazoles, explicit negative charges)
    for i in 0..n {
        if is_carboxylate_c[i] {
            // Place anion at midpoint of carboxylate oxygens (ROCS convention)
            let ox: Vec<usize> = adj[i]
                .iter()
                .map(|&(nb, _)| nb)
                .filter(|&nb| is_carboxylate_o[nb])
                .collect();
            let pos = if !ox.is_empty() {
                centroid(&ox, mol)
            } else {
                mol.atoms[i].coords
            };
            add_feat(ColorType::Anion, pos);
        } else if ((mol.atoms[i].atomic_num == 16 || mol.atoms[i].atomic_num == 15)
            && is_acidic_oxo_center(i, mol, &adj))
            || (mol.atoms[i].formal_charge < 0 && !is_nitro_o[i] && !is_carboxylate_o[i])
        {
            add_feat(ColorType::Anion, mol.atoms[i].coords);
        }
    }

    // Tetrazole ring anion (5-membered aromatic ring with 4 N and 1 C)
    for ring in &aromatic_rings {
        if ring.len() == 5 {
            let n_count = ring
                .iter()
                .filter(|&&a| mol.atoms[a].atomic_num == 7)
                .count();
            if n_count == 4 {
                add_feat(ColorType::Anion, centroid(ring, mol));
            }
        }
    }

    // 6. Emit Cations (guanidinium/amidine, aliphatic basic amines, formal positive charges)
    for i in 0..n {
        let is_aliphatic_basic_amine = mol.atoms[i].atomic_num == 7
            && mol.atoms[i].formal_charge == 0
            && !is_aromatic_atom[i]
            && !is_amide_n[i]
            && !is_sulfonamide_n[i]
            && !is_aniline_n[i]
            && !is_nitro_n[i]
            && !adj[i].iter().any(|&(nb, ord)| {
                ord == BondOrder::Double || ord == BondOrder::Triple || is_guanidine_c[nb]
            });
        if is_guanidine_c[i]
            || (mol.atoms[i].formal_charge > 0 && !is_nitro_n[i])
            || is_aliphatic_basic_amine
        {
            add_feat(ColorType::Cation, mol.atoms[i].coords);
        }
    }

    // 7. Emit H-Bond Donors and Acceptors
    for i in 0..n {
        let atom = &mol.atoms[i];
        let z = atom.atomic_num;
        if z <= 1 {
            continue;
        }

        // Donors: N-H, O-H, S-H (excluding deprotonated carboxylates at pH 7.4)
        let is_donor = match z {
            7 => total_h[i] > 0 && !is_nitro_n[i],
            8 => total_h[i] > 0 && !is_carboxylate_o[i],
            16 => total_h[i] > 0 && heavy_degree(i, mol, &adj) <= 1,
            _ => false,
        };
        if is_donor {
            add_feat(ColorType::Donor, atom.coords);
        }

        // Acceptors: lone-pair O (not nitro O with positive neighbor? actually carbonyl/ether/hydroxyl/carboxylate O are acceptors),
        // lone-pair N (not amide N, not pyrrole N-H, not quaternary N+, not nitro N, not sulfonamide N)
        let is_acceptor = match z {
            8 => !is_nitro_o[i] && atom.formal_charge <= 0,
            7 => {
                atom.formal_charge <= 0
                    && !is_nitro_n[i]
                    && !is_amide_n[i]
                    && !is_sulfonamide_n[i]
                    && !(is_aromatic_atom[i] && total_h[i] > 0) // exclude pyrrole/indole NH
                    && heavy_degree(i, mol, &adj) <= 3
            }
            _ => false,
        };
        if is_acceptor {
            add_feat(ColorType::Acceptor, atom.coords);
        }
    }

    // 8. Emit Hydrophobes (non-polar carbons, halogens Cl/Br/I, aromatic/CF3 F, thioether S)
    let mut hydrophobic_coords: Vec<[f32; 3]> = Vec::new();
    for i in 0..n {
        let atom = &mol.atoms[i];
        let z = atom.atomic_num;
        let is_hydrophobe = match z {
            6 => {
                // Non-polar carbon: not bonded to N, O, or charged atoms (or aromatic C with no polar substituent)
                let polar_nbrs = adj[i]
                    .iter()
                    .filter(|&&(nb, _)| {
                        let nz = mol.atoms[nb].atomic_num;
                        nz == 7 || nz == 8 || mol.atoms[nb].formal_charge != 0
                    })
                    .count();
                polar_nbrs == 0 && !is_carboxylate_c[i] && !is_guanidine_c[i]
            }
            17 | 35 | 53 => true, // Cl, Br, I
            9 => {
                // Organic fluorine bonded to carbon
                adj[i].iter().any(|&(nb, _)| mol.atoms[nb].atomic_num == 6)
            }
            16 => {
                // Thioether or aromatic sulfur (not sulfoxide/sulfone/thiol)
                total_h[i] == 0 && !has_double_bonded_oxygen(i, mol, &adj)
            }
            _ => false,
        };
        if is_hydrophobe {
            hydrophobic_coords.push(atom.coords);
        }
    }

    // Optionally cluster adjacent hydrophobic atoms so large alkyl chains produce compact ROCS hydrophobe centers
    let clustered = cluster_points(&hydrophobic_coords, cff.hydrophobe_cluster_radius);
    for pos in clustered {
        add_feat(ColorType::Hydrophobe, pos);
    }

    features
}

/// Convenience helper: perceives color features in-place on `mol`.
pub fn assign_color_features(mol: &mut Molecule, cff: &ColorForceField) {
    mol.color_features = perceive_color_features(mol, cff);
}

fn heavy_degree(idx: usize, mol: &Molecule, adj: &[Vec<(usize, BondOrder)>]) -> usize {
    adj[idx]
        .iter()
        .filter(|&&(nb, _)| mol.atoms[nb].atomic_num > 1)
        .count()
}

fn has_double_bonded_hetero(idx: usize, mol: &Molecule, adj: &[Vec<(usize, BondOrder)>]) -> bool {
    adj[idx].iter().any(|&(nb, ord)| {
        let z = mol.atoms[nb].atomic_num;
        (ord == BondOrder::Double || ord == BondOrder::Aromatic) && (z == 8 || z == 16)
    })
}

fn has_double_bonded_oxygen(idx: usize, mol: &Molecule, adj: &[Vec<(usize, BondOrder)>]) -> bool {
    adj[idx]
        .iter()
        .any(|&(nb, ord)| mol.atoms[nb].atomic_num == 8 && ord == BondOrder::Double)
}

fn is_acidic_oxo_center(idx: usize, mol: &Molecule, adj: &[Vec<(usize, BondOrder)>]) -> bool {
    let mut dbl_o = 0;
    let mut term_sng_o = 0;
    for &(nb, ord) in &adj[idx] {
        if mol.atoms[nb].atomic_num == 8 {
            if ord == BondOrder::Double {
                dbl_o += 1;
            } else if ord == BondOrder::Single && heavy_degree(nb, mol, adj) == 1 {
                term_sng_o += 1;
            }
        }
    }
    dbl_o >= 1 && term_sng_o >= 1
}

fn centroid(indices: &[usize], mol: &Molecule) -> [f32; 3] {
    let mut s = [0.0f32; 3];
    for &i in indices {
        s[0] += mol.atoms[i].coords[0];
        s[1] += mol.atoms[i].coords[1];
        s[2] += mol.atoms[i].coords[2];
    }
    let inv = 1.0 / (indices.len().max(1) as f32);
    [s[0] * inv, s[1] * inv, s[2] * inv]
}

/// Checks whether a 5- or 6-membered ring is aromatic (explicit aromatic bonds/flags or conjugated pi system).
fn is_ring_aromatic(ring: &[usize], mol: &Molecule, adj: &[Vec<(usize, BondOrder)>]) -> bool {
    // 1. Explicit aromatic atoms or aromatic ring bonds
    let mut all_explicit_arom = true;
    let mut any_arom_bond = false;
    let len = ring.len();
    for k in 0..len {
        let u = ring[k];
        let v = ring[(k + 1) % len];
        if !mol.atoms[u].is_aromatic {
            all_explicit_arom = false;
        }
        if adj[u]
            .iter()
            .any(|&(nb, ord)| nb == v && ord == BondOrder::Aromatic)
        {
            any_arom_bond = true;
        }
    }
    if all_explicit_arom || any_arom_bond {
        return true;
    }

    // 2. Kekule Huckel perception for 6-membered rings (3 alternating endocyclic double bonds, all C/N/O/S)
    let mut endo_double_bonds = 0usize;
    let mut lone_pair_hetero = 0usize;
    for k in 0..len {
        let u = ring[k];
        let v = ring[(k + 1) % len];
        let z = mol.atoms[u].atomic_num;
        if !matches!(z, 6 | 7 | 8 | 16) {
            return false;
        }
        if adj[u]
            .iter()
            .any(|&(nb, ord)| nb == v && ord == BondOrder::Double)
        {
            endo_double_bonds += 1;
        }
        let has_endo_double = adj[u].iter().any(|&(nb, ord)| {
            ord == BondOrder::Double
                && (nb == ring[(k + 1) % len] || nb == ring[(k + len - 1) % len])
        });
        if !has_endo_double && matches!(z, 7 | 8 | 16) {
            lone_pair_hetero += 1;
        }
    }

    match len {
        6 => endo_double_bonds == 3,
        5 => endo_double_bonds == 2 && lone_pair_hetero >= 1,
        _ => false,
    }
}

/// Enumerates all chordless elementary cycles up to `max_len` (fast DFS for drug-like graphs).
fn find_small_rings(n: usize, adj: &[Vec<(usize, BondOrder)>], max_len: usize) -> Vec<Vec<usize>> {
    let mut seen: BTreeSet<Vec<usize>> = BTreeSet::new();
    let mut rings = Vec::new();
    let mut path = Vec::with_capacity(max_len);

    for start in 0..n {
        if adj[start].len() < 2 {
            continue;
        }
        path.clear();
        path.push(start);
        dfs_rings(start, start, max_len, adj, &mut path, &mut seen, &mut rings);
    }
    rings
}

fn dfs_rings(
    start: usize,
    curr: usize,
    max_len: usize,
    adj: &[Vec<(usize, BondOrder)>],
    path: &mut Vec<usize>,
    seen: &mut BTreeSet<Vec<usize>>,
    rings: &mut Vec<Vec<usize>>,
) {
    for &(next, _) in &adj[curr] {
        if next < start {
            // Canonical ordering: start is always the minimum vertex in the cycle
            continue;
        }
        if next == start {
            if path.len() >= 3 {
                // Canonicalize direction (compare second vs last element)
                let mut key = path.clone();
                if key.len() >= 3 && key[1] > key[key.len() - 1] {
                    key[1..].reverse();
                }
                if seen.insert(key.clone()) {
                    rings.push(key);
                }
            }
            continue;
        }
        if path.len() < max_len && !path.contains(&next) {
            path.push(next);
            dfs_rings(start, next, max_len, adj, path, seen, rings);
            path.pop();
        }
    }
}

/// Greedy single-linkage spatial clustering for hydrophobic atoms.
fn cluster_points(points: &[[f32; 3]], radius: f32) -> Vec<[f32; 3]> {
    if points.is_empty() {
        return Vec::new();
    }
    if radius <= 0.0 {
        return points.to_vec();
    }
    let r2 = radius * radius;
    let mut visited = vec![false; points.len()];
    let mut centers = Vec::new();

    for i in 0..points.len() {
        if visited[i] {
            continue;
        }
        visited[i] = true;
        let mut sum = points[i];
        let mut count = 1usize;
        // Gather immediate neighbors within cluster radius (caps cluster span so long chains produce multiple centers)
        for j in (i + 1)..points.len() {
            if visited[j] {
                continue;
            }
            let dx = points[j][0] - points[i][0];
            let dy = points[j][1] - points[i][1];
            let dz = points[j][2] - points[i][2];
            if dx * dx + dy * dy + dz * dz <= r2 {
                visited[j] = true;
                sum[0] += points[j][0];
                sum[1] += points[j][1];
                sum[2] += points[j][2];
                count += 1;
            }
        }
        let inv = 1.0 / (count as f32);
        centers.push([sum[0] * inv, sum[1] * inv, sum[2] * inv]);
    }
    centers
}
