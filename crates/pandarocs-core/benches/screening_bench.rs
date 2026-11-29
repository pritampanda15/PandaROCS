use criterion::{black_box, criterion_group, criterion_main, Criterion, Throughput};
use pandarocs_core::{
    align_conformers, read_molecules_file, screen_slice, AlignConfig, AlignScratch, ConformerRep,
    MultiStart, OptMode, ScoringParams, ScreenConfig,
};

fn bench_alignment_and_screening(c: &mut Criterion) {
    let q_path = format!(
        "{}/../../examples/data/ibuprofen_query.sdf",
        env!("CARGO_MANIFEST_DIR")
    );
    let p_path = format!(
        "{}/../../examples/data/nsaid_panel.sdf",
        env!("CARGO_MANIFEST_DIR")
    );
    let query = read_molecules_file(q_path).unwrap().remove(0);
    let panel = read_molecules_file(p_path).unwrap();
    let params = ScoringParams::default();
    let q_rep = ConformerRep::from_molecule(&query, &params).unwrap();
    let fit_rep = ConformerRep::from_molecule(&panel[2], &params).unwrap(); // Naproxen

    let mut group = c.benchmark_group("pairwise_align");
    for (label, mode) in [
        ("shape_only_4start", OptMode::Shape),
        ("combo_4start", OptMode::Combo),
    ] {
        let cfg = AlignConfig {
            opt_mode: mode,
            starts: MultiStart::Four,
            scoring: params.clone(),
            ..AlignConfig::default()
        };
        group.bench_function(label, |b| {
            let mut scratch = AlignScratch::default();
            b.iter(|| {
                black_box(align_conformers(
                    black_box(&q_rep.view()),
                    black_box(&fit_rep.view()),
                    &cfg,
                    &mut scratch,
                ))
            });
        });
    }
    group.finish();

    // Parallel batch screening benchmark (1,000 conformers)
    let lib: Vec<ConformerRep> = (0..1_000)
        .map(|i| {
            let mut rep = ConformerRep::from_molecule(&panel[i % panel.len()], &params).unwrap();
            rep.name = format!("CONF_{i:05}");
            rep
        })
        .collect();

    let mut sgroup = c.benchmark_group("parallel_screen_1k");
    sgroup.throughput(Throughput::Elements(lib.len() as u64));
    let scfg = ScreenConfig {
        align: AlignConfig {
            opt_mode: OptMode::Combo,
            starts: MultiStart::Four,
            scoring: params,
            ..AlignConfig::default()
        },
        top_k: 25,
        min_score: 0.0,
        best_per_mol: false,
        use_cauchy_schwarz_prefilter: false,
        ..ScreenConfig::default()
    };
    sgroup.bench_function("combo_4start_rayon", |b| {
        b.iter(|| black_box(screen_slice(&q_rep, &lib, &scfg)));
    });
    sgroup.finish();
}

criterion_group!(benches, bench_alignment_and_screening);
criterion_main!(benches);
