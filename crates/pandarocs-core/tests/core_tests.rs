use pandarocs_core::exclusion::{ExclusionSphere, ExclusionVolume};
use pandarocs_core::gaussian::{
    cauchy_schwarz_max_tanimoto, grant_pickup_kappa, ConformerRep, ScoringParams, GRANT_PICKUP_P,
};
use pandarocs_core::io::{
    parse_mol2, parse_sdf, read_molecules_file, stream_molecules_file, write_sdf,
};
use pandarocs_core::math::{quat_normalize_f64, quat_to_mat3_f64};
use pandarocs_core::molecule::{Atom, Bond, BondOrder, ColorForceField, ColorType, Molecule};
use pandarocs_core::optimizer::{
    align_conformers, align_conformers_with_exclusion, align_molecules, eval_objective_and_grad,
    eval_objective_and_grad_with_exclusion, AlignConfig, AlignScratch, MultiStart, OptMode,
    ScoreMetric,
};
use pandarocs_core::pharmacophore::perceive_color_features;
use pandarocs_core::qsar::{ApplicabilityDomain, QsarModel};
use pandarocs_core::screener::{
    screen_prodb, screen_slice, screen_slice_multi, ConsensusMode, ScreenConfig,
};
use pandarocs_core::simd::{shape_overlap_and_grad_f64, shape_overlap_and_grad_simd};
use pandarocs_core::store::{ProdbBuilder, ProdbStore, ProdbStreamBuilder};
use pandarocs_core::validation::compute_enrichment;
use std::f64::consts::PI;

fn load_example_query() -> Molecule {
    let path = format!(
        "{}/../../examples/data/ibuprofen_query.sdf",
        env!("CARGO_MANIFEST_DIR")
    );
    let mut mols = read_molecules_file(path).expect("load ibuprofen query");
    mols.remove(0)
}

fn load_example_panel() -> Vec<Molecule> {
    let path = format!(
        "{}/../../examples/data/nsaid_panel.sdf",
        env!("CARGO_MANIFEST_DIR")
    );
    read_molecules_file(path).expect("load nsaid panel")
}

#[test]
fn test_grant_pickup_single_atom_volume_identity() {
    // Verify integral of single Gaussian atom equals hard-sphere volume (4/3)*pi*r^3
    let r = 1.70f64;
    let p = GRANT_PICKUP_P;
    let kappa = grant_pickup_kappa(p);
    let alpha = kappa / (r * r);
    let gaussian_vol = p * (PI / alpha).powf(1.5);
    let hard_sphere_vol = (4.0 / 3.0) * PI * r.powi(3);
    assert!(
        (gaussian_vol - hard_sphere_vol).abs() < 1e-10,
        "gaussian={gaussian_vol}, sphere={hard_sphere_vol}"
    );
}

#[test]
fn test_simd_matches_f64_reference_overlap_and_gradient() {
    let query = load_example_query();
    let panel = load_example_panel();
    let params = ScoringParams::default();
    let q_rep = ConformerRep::from_molecule(&query, &params).unwrap();
    let f_rep = ConformerRep::from_molecule(&panel[2], &params).unwrap(); // Naproxen

    let (q_unit, _) = quat_normalize_f64([0.72, -0.31, 0.54, -0.30]);
    let rot = quat_to_mat3_f64(q_unit);
    let trans = [0.65, -0.42, 0.33];

    let ref_og = shape_overlap_and_grad_f64(&q_rep.view(), &f_rep.view(), &rot, &trans);
    let simd_og = shape_overlap_and_grad_simd(&q_rep.view(), &f_rep.view(), &rot, &trans);

    let rel_ov = (ref_og.overlap - simd_og.overlap).abs() / ref_og.overlap.abs().max(1.0);
    assert!(
        rel_ov < 2e-5,
        "SIMD overlap mismatch: ref={}, simd={}, rel={}",
        ref_og.overlap,
        simd_og.overlap,
        rel_ov
    );

    for k in 0..3 {
        let err = (ref_og.force[k] - simd_og.force[k]).abs();
        let scale = ref_og.force[k].abs().max(1.0);
        assert!(
            err / scale < 5e-5,
            "SIMD force[{k}] mismatch: ref={}, simd={}",
            ref_og.force[k],
            simd_og.force[k]
        );
    }

    for r in 0..3 {
        for c in 0..3 {
            let err = (ref_og.torque_mat[r][c] - simd_og.torque_mat[r][c]).abs();
            let scale = ref_og.torque_mat[r][c].abs().max(1.0);
            assert!(
                err / scale < 1e-4,
                "SIMD torque[{r}][{c}] mismatch: ref={}, simd={}",
                ref_og.torque_mat[r][c],
                simd_og.torque_mat[r][c]
            );
        }
    }
}

#[test]
fn test_analytical_quaternion_gradient_vs_finite_difference() {
    let query = load_example_query();
    let panel = load_example_panel();
    let params = ScoringParams::default();
    let q_rep = ConformerRep::from_molecule(&query, &params).unwrap();
    let f_rep = ConformerRep::from_molecule(&panel[1], &params).unwrap(); // Flurbiprofen

    let theta = [0.85, -0.25, 0.35, 0.30, 0.4, -0.3, 0.25];
    let eps = 1e-4;

    for mode in [OptMode::Shape, OptMode::Combo] {
        let cfg = AlignConfig {
            opt_mode: mode,
            ..AlignConfig::default()
        };
        let (_, grad, _, _) = eval_objective_and_grad(&q_rep.view(), &f_rep.view(), &theta, &cfg);

        for dim in 0..7 {
            let mut tp = theta;
            let mut tm = theta;
            tp[dim] += eps;
            tm[dim] -= eps;
            let (fp, _, _, _) = eval_objective_and_grad(&q_rep.view(), &f_rep.view(), &tp, &cfg);
            let (fm, _, _, _) = eval_objective_and_grad(&q_rep.view(), &f_rep.view(), &tm, &cfg);
            let fd = (fp - fm) / (2.0 * eps);
            let abs_err = (grad[dim] - fd).abs();
            let rel_err = abs_err / fd.abs().max(1e-2);
            assert!(
                rel_err < 5e-3 || abs_err < 5e-4,
                "Gradient mismatch in mode {:?} dim {dim}: analytical={}, fd={}, abs_err={}",
                mode,
                grad[dim],
                fd,
                abs_err
            );
        }
    }
}

#[test]
fn test_self_alignment_recovers_exact_pose_under_rotation_and_translation() {
    let query = load_example_query();
    let panel = load_example_panel();
    let rotated = &panel[0]; // Ibuprofen_rotated

    let cfg = AlignConfig {
        opt_mode: OptMode::Combo,
        starts: MultiStart::Four,
        ..AlignConfig::default()
    };

    let (res, aligned) = align_molecules(&query, rotated, &cfg).unwrap();
    assert!(
        res.scores.shape_tanimoto > 0.998,
        "expected self ShapeTanimoto > 0.998, got {}",
        res.scores.shape_tanimoto
    );
    assert!(
        res.scores.color_tanimoto > 0.998,
        "expected self ColorTanimoto > 0.998, got {}",
        res.scores.color_tanimoto
    );
    assert!(
        res.scores.tanimoto_combo > 1.996,
        "expected self TanimotoCombo > 1.996, got {}",
        res.scores.tanimoto_combo
    );

    // Check 3D heavy-atom RMSD of aligned pose vs original query!
    // (Symmetric atoms on phenyl or isobutyl could swap if symmetric, so check centroid distance + nearest-atom RMSD)
    let mut sum_sq = 0.0f64;
    for a in &aligned.atoms {
        let mut best_d2 = f64::INFINITY;
        for b in &query.atoms {
            if a.atomic_num == b.atomic_num {
                let dx = (a.coords[0] - b.coords[0]) as f64;
                let dy = (a.coords[1] - b.coords[1]) as f64;
                let dz = (a.coords[2] - b.coords[2]) as f64;
                best_d2 = best_d2.min(dx * dx + dy * dy + dz * dz);
            }
        }
        sum_sq += best_d2;
    }
    let rmsd = (sum_sq / aligned.atoms.len() as f64).sqrt();
    assert!(
        rmsd < 0.05,
        "expected aligned RMSD < 0.05 Å, got {rmsd:.4} Å"
    );
}

#[test]
fn test_pharmacophore_perception_ibuprofen_and_amine() {
    let ibu = load_example_query();
    let cff = ColorForceField::implicit_mills_dean();
    let feats = perceive_color_features(&ibu, &cff);

    let count = |t: ColorType| feats.iter().filter(|f| f.color_type == t).count();
    assert_eq!(
        count(ColorType::Ring),
        1,
        "Ibuprofen has 1 aromatic phenyl ring"
    );
    assert_eq!(
        count(ColorType::Anion),
        1,
        "Ibuprofen has 1 carboxylate anion"
    );
    assert!(
        count(ColorType::Acceptor) >= 2,
        "Ibuprofen carboxylate has 2 acceptor oxygens"
    );
    assert!(
        count(ColorType::Hydrophobe) >= 2,
        "Ibuprofen has hydrophobic isobutyl & phenyl carbons"
    );

    // Simple aliphatic amine (ethylamine) -> should perceive Cation + Donor + Acceptor
    let amine = Molecule::new(
        "Ethylamine",
        vec![
            Atom::new(6, [0.0, 0.0, 0.0]),
            Atom::new(6, [1.54, 0.0, 0.0]),
            Atom::new(7, [2.25, 1.25, 0.0]),
        ],
        vec![
            Bond {
                a: 0,
                b: 1,
                order: BondOrder::Single,
            },
            Bond {
                a: 1,
                b: 2,
                order: BondOrder::Single,
            },
        ],
    );
    let a_feats = perceive_color_features(&amine, &cff);
    assert!(a_feats.iter().any(|f| f.color_type == ColorType::Cation));
    assert!(a_feats.iter().any(|f| f.color_type == ColorType::Donor));
}

#[test]
fn test_nsaid_scaffold_hopping_enrichment() {
    let query = load_example_query();
    let panel = load_example_panel();
    let params = ScoringParams::default();
    let q_rep = ConformerRep::from_molecule(&query, &params).unwrap();
    let lib_reps: Vec<_> = panel
        .iter()
        .map(|m| ConformerRep::from_molecule(m, &params).unwrap())
        .collect();

    let cfg = ScreenConfig {
        align: AlignConfig {
            opt_mode: OptMode::Combo,
            starts: MultiStart::Ten,
            ..AlignConfig::default()
        },
        top_k: 10,
        min_score: 0.0,
        best_per_mol: false,
        use_cauchy_schwarz_prefilter: false,
        ..ScreenConfig::default()
    };

    let report = screen_slice(&q_rep, &lib_reps, &cfg);
    assert_eq!(report.hits.len(), panel.len());
    assert_eq!(report.hits[0].conf_name, "Ibuprofen_rotated");

    let score_of = |name: &str| {
        report
            .hits
            .iter()
            .find(|h| h.conf_name == name)
            .unwrap()
            .scores
            .tanimoto_combo
    };

    let flu = score_of("Flurbiprofen");
    let nap = score_of("Naproxen");
    let caf = score_of("Caffeine");

    assert!(
        flu > caf + 0.15 && nap > caf + 0.15,
        "Expected COX NSAID scaffold hops (Flurbiprofen={flu:.3}, Naproxen={nap:.3}) to outscore Caffeine decoy ({caf:.3})"
    );
}

#[test]
fn test_prodb_roundtrip_and_cauchy_schwarz_zero_false_negatives() {
    let query = load_example_query();
    let panel = load_example_panel();
    let params = ScoringParams::default();

    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("test.prodb");

    let mut builder = ProdbBuilder::new(params.clone());
    let (added, skipped) = builder.push_molecules_parallel(&panel);
    assert_eq!(added, panel.len());
    assert_eq!(skipped, 0);
    let stats = builder.write_to_file(&db_path).unwrap();
    assert_eq!(stats.num_conformers as usize, panel.len());

    let store = ProdbStore::open(&db_path).unwrap();
    assert_eq!(store.len(), panel.len());

    let q_rep = ConformerRep::from_molecule(&query, &params).unwrap();
    let lib_reps: Vec<_> = panel
        .iter()
        .map(|m| ConformerRep::from_molecule(m, &params).unwrap())
        .collect();

    let cfg = ScreenConfig {
        align: AlignConfig {
            opt_mode: OptMode::Combo,
            starts: MultiStart::Four,
            rank_metric: ScoreMetric::TanimotoCombo,
            scoring: params,
            ..AlignConfig::default()
        },
        top_k: 10,
        min_score: 0.0,
        best_per_mol: false,
        use_cauchy_schwarz_prefilter: false,
        ..ScreenConfig::default()
    };

    let r_mem = screen_slice(&q_rep, &lib_reps, &cfg);
    let r_db = screen_prodb(&q_rep, &store, &cfg);

    assert_eq!(r_mem.hits.len(), r_db.hits.len());
    for (a, b) in r_mem.hits.iter().zip(r_db.hits.iter()) {
        assert_eq!(a.conf_name, b.conf_name);
        assert!(
            (a.scores.tanimoto_combo - b.scores.tanimoto_combo).abs() < 1e-4,
            "prodb vs in-memory score mismatch"
        );
    }

    // Verify Cauchy-Schwarz upper bound >= exact aligned score for every pair
    let mut scratch = AlignScratch::default();
    for fit in &lib_reps {
        let res = align_conformers(&q_rep.view(), &fit.view(), &cfg.align, &mut scratch);
        let cs_shape =
            cauchy_schwarz_max_tanimoto(q_rep.self_shape_overlap, fit.self_shape_overlap);
        let cs_color =
            cauchy_schwarz_max_tanimoto(q_rep.self_color_overlap, fit.self_color_overlap);
        assert!(
            res.scores.shape_tanimoto <= cs_shape + 1e-4,
            "ShapeTanimoto {} exceeded Cauchy-Schwarz bound {}",
            res.scores.shape_tanimoto,
            cs_shape
        );
        assert!(
            res.scores.color_tanimoto <= cs_color + 1e-4,
            "ColorTanimoto {} exceeded Cauchy-Schwarz bound {}",
            res.scores.color_tanimoto,
            cs_color
        );
    }
}

#[test]
fn test_sdf_v2000_v3000_and_mol2_io() {
    // Round-trip V2000 SDF
    let query = load_example_query();
    let mut buf = Vec::new();
    write_sdf(&mut buf, std::slice::from_ref(&query)).unwrap();
    let reparsed = parse_sdf(&String::from_utf8(buf).unwrap()).unwrap();
    assert_eq!(reparsed.len(), 1);
    assert_eq!(reparsed[0].atoms.len(), query.atoms.len());
    assert_eq!(reparsed[0].bonds.len(), query.bonds.len());

    // V3000 SDF
    let v3000 = "\
Acetate_V3000
  PandaROCS

  0  0  0     0  0            999 V3000
M  V30 BEGIN CTAB
M  V30 COUNTS 4 3 0 0 0
M  V30 BEGIN ATOM
M  V30 1 C 0.0 0.0 0.0 0
M  V30 2 C 1.5 0.0 0.0 0
M  V30 3 O 2.1 1.1 0.0 0
M  V30 4 O 2.1 -1.1 0.0 0 CHG=-1
M  V30 END ATOM
M  V30 BEGIN BOND
M  V30 1 1 1 2
M  V30 2 2 2 3
M  V30 3 1 2 4
M  V30 END BOND
M  V30 END CTAB
M  END
$$$$
";
    let m3 = parse_sdf(v3000).unwrap();
    assert_eq!(m3.len(), 1);
    assert_eq!(m3[0].atoms.len(), 4);
    assert_eq!(m3[0].atoms[3].formal_charge, -1);

    // Tripos MOL2
    let mol2 = "\
@<TRIPOS>MOLECULE
Benzene_MOL2
6 6 0 0 0
SMALL
NO_CHARGES

@<TRIPOS>ATOM
1 C1  1.3950  0.0000  0.0000 C.ar 1 LIG 0.0
2 C2  0.6975  1.2081  0.0000 C.ar 1 LIG 0.0
3 C3 -0.6975  1.2081  0.0000 C.ar 1 LIG 0.0
4 C4 -1.3950  0.0000  0.0000 C.ar 1 LIG 0.0
5 C5 -0.6975 -1.2081  0.0000 C.ar 1 LIG 0.0
6 C6  0.6975 -1.2081  0.0000 C.ar 1 LIG 0.0
@<TRIPOS>BOND
1 1 2 ar
2 2 3 ar
3 3 4 ar
4 4 5 ar
5 5 6 ar
6 6 1 ar
";
    let m2 = parse_mol2(mol2).unwrap();
    assert_eq!(m2.len(), 1);
    assert_eq!(m2[0].atoms.len(), 6);
    assert!(m2[0].atoms[0].is_aromatic);
    let feats = perceive_color_features(&m2[0], &ColorForceField::implicit_mills_dean());
    assert!(feats.iter().any(|f| f.color_type == ColorType::Ring));
}

#[test]
fn test_receptor_exclusion_volume_gradient_and_pdb_mmcif_parsing() {
    let query = load_example_query();
    let panel = load_example_panel();
    let params = ScoringParams::default();
    let q_rep = ConformerRep::from_molecule(&query, &params).unwrap();
    let f_rep = ConformerRep::from_molecule(&panel[1], &params).unwrap(); // Flurbiprofen

    // Synthetic PDB pocket atom near query (3.5 Å above ring) + water (must be skipped)
    let pdb = "\
ATOM      1  CA  VAL A 349       0.000   0.000   3.500  1.00 20.00           C
ATOM      2  OG  SER A 530       2.500   1.000   2.800  1.00 20.00           O
ATOM      3  O   HOH A 901       0.000   0.000   2.500  1.00 20.00           O
";
    let ev_pdb = ExclusionVolume::from_pdb_str(pdb, &query, 6.0);
    assert_eq!(
        ev_pdb.len(),
        2,
        "Expected 2 heavy pocket atoms (HOH excluded)"
    );

    let mmcif = "\
loop_
_atom_site.group_PDB
_atom_site.label_comp_id
_atom_site.type_symbol
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM VAL C 0.000 0.000 3.500
ATOM SER O 2.500 1.000 2.800
ATOM HOH O 0.000 0.000 2.500
";
    let ev_cif = ExclusionVolume::from_mmcif_str(mmcif, &query, 6.0);
    assert_eq!(ev_cif.len(), 2, "Expected 2 mmCIF pocket atoms");

    // Verify finite-difference gradient with active exclusion volume
    let excl = ExclusionVolume {
        spheres: vec![
            ExclusionSphere::custom([0.5, 0.2, 2.2], 1.5, 1.0),
            ExclusionSphere::custom([-2.0, 1.0, 2.0], 1.5, 1.0),
        ],
    };
    let can_excl = excl.to_canonical(&q_rep.orig_to_canonical);
    let cfg = AlignConfig {
        opt_mode: OptMode::Combo,
        clash_weight: 0.8,
        ..AlignConfig::default()
    };
    let theta = [0.85, -0.25, 0.35, 0.30, 0.4, -0.3, 0.25];
    let eps = 1e-4;
    let (_, grad, _, _, clash) = eval_objective_and_grad_with_exclusion(
        &q_rep.view(),
        &f_rep.view(),
        &theta,
        &cfg,
        Some(&can_excl),
    );
    assert!(clash > 0.0);
    for dim in 0..7 {
        let mut tp = theta;
        let mut tm = theta;
        tp[dim] += eps;
        tm[dim] -= eps;
        let (fp, _, _, _, _) = eval_objective_and_grad_with_exclusion(
            &q_rep.view(),
            &f_rep.view(),
            &tp,
            &cfg,
            Some(&can_excl),
        );
        let (fm, _, _, _, _) = eval_objective_and_grad_with_exclusion(
            &q_rep.view(),
            &f_rep.view(),
            &tm,
            &cfg,
            Some(&can_excl),
        );
        let fd = (fp - fm) / (2.0 * eps);
        let err = (grad[dim] - fd).abs();
        assert!(
            err / fd.abs().max(1e-2) < 5e-3 || err < 5e-4,
            "Exclusion gradient mismatch dim {dim}: analytical={}, fd={}",
            grad[dim],
            fd
        );
    }

    // Confirm alignment runs cleanly with exclusion volume
    let mut scratch = AlignScratch::default();
    let res = align_conformers_with_exclusion(
        &q_rep.view(),
        &f_rep.view(),
        &cfg,
        Some(&can_excl),
        &mut scratch,
    );
    assert!(res.scores.tanimoto_combo > 0.5);
}

#[test]
fn test_streaming_prodb_v2_and_3d_reconstruction() {
    let query = load_example_query();
    let panel_path = format!(
        "{}/../../examples/data/nsaid_panel.sdf",
        env!("CARGO_MANIFEST_DIR")
    );
    let params = ScoringParams::default();

    let dir = tempfile::tempdir().unwrap();
    let db_path = dir.path().join("stream_v2.prodb");

    let mut sb = ProdbStreamBuilder::new(params.clone(), &db_path).unwrap();
    let mut total = 0usize;
    stream_molecules_file(&panel_path, 2, |chunk| {
        let (added, _) = sb.push_molecules_parallel(chunk)?;
        total += added;
        Ok(())
    })
    .unwrap();
    let stats = sb.finish(&db_path).unwrap();
    assert_eq!(stats.version, 2);
    assert_eq!(stats.num_conformers as usize, total);

    let store = ProdbStore::open(&db_path).unwrap();
    let q_rep = ConformerRep::from_molecule(&query, &params).unwrap();
    let cfg = ScreenConfig {
        align: AlignConfig {
            scoring: params.clone(),
            ..AlignConfig::default()
        },
        best_per_mol: false,
        ..ScreenConfig::default()
    };
    let report = screen_prodb(&q_rep, &store, &cfg);
    assert_eq!(report.hits.len(), total);
    assert_eq!(report.hits[0].conf_name, "Ibuprofen_rotated");

    // Reconstruct aligned Flurbiprofen directly from .prodb v2 (must recover F atom + covalent bonds!)
    let flu_hit = report
        .hits
        .iter()
        .find(|h| h.conf_name == "Flurbiprofen")
        .unwrap();
    let recon = store.reconstruct_aligned_molecule(
        flu_hit.conf_index,
        &flu_hit.transform,
        &params.color_ff,
    );
    assert_eq!(recon.atoms.len(), 18, "Flurbiprofen has 18 heavy atoms");
    assert!(
        recon.atoms.iter().any(|a| a.atomic_num == 9),
        "Must preserve Fluorine element ID"
    );
    assert!(
        recon.bonds.len() >= 18,
        "Must infer covalent bonds from 3D coordinates"
    );
    assert!(
        !recon.color_features.is_empty(),
        "Must preserve aligned color features"
    );
}

#[test]
fn test_multi_query_consensus_and_enrichment_metrics() {
    let query1 = load_example_query();
    let panel = load_example_panel();
    let query2 = panel[2].clone(); // Naproxen
    let params = ScoringParams::default();

    let q_reps = vec![
        ConformerRep::from_molecule(&query1, &params).unwrap(),
        ConformerRep::from_molecule(&query2, &params).unwrap(),
    ];
    let lib_reps: Vec<_> = panel
        .iter()
        .map(|m| ConformerRep::from_molecule(m, &params).unwrap())
        .collect();

    for mode in [
        ConsensusMode::Max,
        ConsensusMode::Mean,
        ConsensusMode::ReciprocalRank,
    ] {
        let cfg = ScreenConfig {
            consensus: mode,
            best_per_mol: false,
            ..ScreenConfig::default()
        };
        let rep = screen_slice_multi(&q_reps, None, &lib_reps, &cfg);
        assert_eq!(rep.hits.len(), panel.len());
        // Caffeine decoy should never be rank #1 under any consensus strategy
        assert_ne!(rep.hits[0].conf_name, "Caffeine");
    }

    // Exact ROC-AUC & BEDROC sanity check
    let perfect = vec![
        (2.0, true),
        (1.8, true),
        (1.5, true),
        (0.9, false),
        (0.8, false),
        (0.5, false),
        (0.4, false),
        (0.3, false),
        (0.2, false),
        (0.1, false),
    ];
    let m_perf = compute_enrichment(&perfect);
    assert!((m_perf.roc_auc - 1.0).abs() < 1e-9);
    assert!((m_perf.bedroc_20 - 1.0).abs() < 1e-6);
    assert!(m_perf.ef_10 > 3.0);

    let worst: Vec<(f32, bool)> = perfect.iter().map(|&(s, a)| (2.0 - s, a)).collect();
    let m_worst = compute_enrichment(&worst);
    assert!(m_worst.roc_auc < 1e-9);
    assert!(m_worst.bedroc_20 < 1e-6);
}

#[test]
fn test_3d_rocs_gp_qsar_cox2_potency_prediction() {
    let sar_path = format!(
        "{}/../../examples/data/cox2_sar_train.sdf",
        env!("CARGO_MANIFEST_DIR")
    );
    let train_mols = read_molecules_file(sar_path).expect("load COX-2 SAR training SDF");
    let panel = load_example_panel();
    let params = ScoringParams::default();

    let model = QsarModel::fit_from_molecules(&train_mols, Some("pIC50"), &params, OptMode::Combo)
        .expect("fit 3D-ROCS GP QSAR model");

    assert_eq!(model.cv_metrics.n_train, 12);
    assert!(
        model.cv_metrics.loo_q2 > 0.45,
        "Expected positive LOO Q2 > 0.45 on COX-2 SAR series, got {:.3}",
        model.cv_metrics.loo_q2
    );
    assert!(
        model.cv_metrics.spearman_rho > 0.70,
        "Expected strong rank correlation > 0.70, got {:.3}",
        model.cv_metrics.spearman_rho
    );

    let preds = model.predict_molecules(&panel, None).unwrap();
    let p_of = |name: &str| preds.iter().find(|p| p.name == name).unwrap();
    let flu = p_of("Flurbiprofen");
    let nap = p_of("Naproxen");
    let caf = p_of("Caffeine");

    assert!(
        flu.pred_pic50 > nap.pred_pic50 && nap.pred_pic50 > caf.pred_pic50 + 1.2,
        "Expected potency rank Flurbiprofen ({:.2}) > Naproxen ({:.2}) >> Caffeine ({:.2})",
        flu.pred_pic50,
        nap.pred_pic50,
        caf.pred_pic50
    );
    assert_eq!(flu.applicability, ApplicabilityDomain::High);
    assert!(
        flu.pred_ic50_nm < 1_000.0,
        "Flurbiprofen predicted IC50 should be sub-micromolar"
    );
}

#[cfg(feature = "gpu")]
#[test]
fn test_gpu_metal_alignment_accuracy() {
    let Ok(gpu) = pandarocs_core::GpuScreener::new() else {
        eprintln!("Skipping GPU test: no hardware GPU adapter detected on this host");
        return;
    };
    eprintln!(
        "Testing GPU backend: {} ({}, {})",
        gpu.info.name, gpu.info.backend, gpu.info.device_type
    );
    let query = load_example_query();
    let panel = load_example_panel();
    let params = ScoringParams::default();
    let q_rep = ConformerRep::from_molecule(&query, &params).unwrap();
    let reps: Vec<ConformerRep> = panel
        .iter()
        .map(|m| ConformerRep::from_molecule(m, &params).unwrap())
        .collect();

    let report = gpu
        .screen_slice(&q_rep, &reps, OptMode::Combo, &params.color_ff, 4, 24)
        .expect("GPU screen_slice failed");
    assert_eq!(report.hits.len(), reps.len());

    let score_of = |name: &str| {
        let idx = panel.iter().position(|m| m.name == name).unwrap();
        report.hits[idx].scores.tanimoto_combo
    };
    let s_ibu = score_of("Ibuprofen_rotated");
    let s_flu = score_of("Flurbiprofen");
    let s_nap = score_of("Naproxen");
    let s_caf = score_of("Caffeine");
    eprintln!(
        "GPU Scores -> Ibuprofen={:.4}, Flurbiprofen={:.4}, Naproxen={:.4}, Caffeine={:.4}",
        s_ibu, s_flu, s_nap, s_caf
    );
    assert!(
        s_ibu > 1.98,
        "Expected GPU self-alignment > 1.98, got {s_ibu:.4}"
    );
    assert!(
        s_flu > 1.50 && s_flu > s_nap && s_nap > s_caf,
        "Expected GPU ranking Flurbiprofen ({s_flu:.3}) > Naproxen ({s_nap:.3}) > Caffeine ({s_caf:.3})"
    );
}
