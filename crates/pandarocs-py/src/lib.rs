#![allow(clippy::useless_conversion)]

use pandarocs_core::{
    active_simd_backend, align_molecules, compute_enrichment as core_compute_enrichment,
    parse_mol2, parse_sdf, perceive_color_features, read_molecules_file, screen_prodb_multi,
    stream_molecules_file, write_sdf, AlignConfig, ColorForceField, ConformerRep, ConsensusMode,
    ExclusionVolume, Molecule, MultiStart, OptMode, ProdbStore, ProdbStreamBuilder, QsarModel,
    RadiiMode, ScoreMetric, ScoringParams, ScreenConfig,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

fn to_py_err(e: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(e.to_string())
}

fn parse_opt_mode(s: &str) -> PyResult<OptMode> {
    match s.to_ascii_lowercase().as_str() {
        "combo" => Ok(OptMode::Combo),
        "shape" => Ok(OptMode::Shape),
        other => Err(PyValueError::new_err(format!(
            "invalid opt_mode '{other}', expected 'combo' or 'shape'"
        ))),
    }
}

fn parse_metric(s: &str) -> PyResult<ScoreMetric> {
    match s.to_ascii_lowercase().as_str() {
        "tanimoto_combo" | "tanimotocombo" => Ok(ScoreMetric::TanimotoCombo),
        "shape_tanimoto" | "shapetanimoto" => Ok(ScoreMetric::ShapeTanimoto),
        "color_tanimoto" | "colortanimoto" => Ok(ScoreMetric::ColorTanimoto),
        "ref_tversky_combo" => Ok(ScoreMetric::RefTverskyCombo),
        "fit_tversky_combo" => Ok(ScoreMetric::FitTverskyCombo),
        "shape_ref_tversky" => Ok(ScoreMetric::ShapeRefTversky),
        "shape_fit_tversky" => Ok(ScoreMetric::ShapeFitTversky),
        other => Err(PyValueError::new_err(format!("unknown metric '{other}'"))),
    }
}

fn parse_consensus(s: &str) -> PyResult<ConsensusMode> {
    match s.to_ascii_lowercase().as_str() {
        "max" => Ok(ConsensusMode::Max),
        "mean" => Ok(ConsensusMode::Mean),
        "rrf" | "reciprocal_rank" => Ok(ConsensusMode::ReciprocalRank),
        other => Err(PyValueError::new_err(format!(
            "invalid consensus '{other}', expected 'max', 'mean', or 'rrf'"
        ))),
    }
}

fn parse_starts(starts: usize) -> PyResult<MultiStart> {
    match starts {
        4 => Ok(MultiStart::Four),
        10 => Ok(MultiStart::Ten),
        _ => Err(PyValueError::new_err("starts must be 4 or 10")),
    }
}

/// 3D molecule / conformer with perceived ROCS pharmacophore ("color") features.
#[pyclass(name = "Molecule")]
#[derive(Clone)]
pub struct PyMolecule {
    inner: Molecule,
}

#[pymethods]
impl PyMolecule {
    #[staticmethod]
    fn from_file(path: &str) -> PyResult<Vec<PyMolecule>> {
        let mols = read_molecules_file(path).map_err(to_py_err)?;
        Ok(mols.into_iter().map(|inner| PyMolecule { inner }).collect())
    }

    #[staticmethod]
    fn from_sdf_str(sdf: &str) -> PyResult<Vec<PyMolecule>> {
        let mols = parse_sdf(sdf).map_err(to_py_err)?;
        Ok(mols.into_iter().map(|inner| PyMolecule { inner }).collect())
    }

    #[staticmethod]
    fn from_mol2_str(mol2: &str) -> PyResult<Vec<PyMolecule>> {
        let mols = parse_mol2(mol2).map_err(to_py_err)?;
        Ok(mols.into_iter().map(|inner| PyMolecule { inner }).collect())
    }

    fn to_sdf_str(&self) -> PyResult<String> {
        let mut buf = Vec::new();
        write_sdf(&mut buf, std::slice::from_ref(&self.inner)).map_err(to_py_err)?;
        String::from_utf8(buf).map_err(to_py_err)
    }

    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }

    #[getter]
    fn num_atoms(&self) -> usize {
        self.inner.atoms.len()
    }

    #[getter]
    fn num_heavy_atoms(&self) -> usize {
        self.inner.heavy_atom_count()
    }

    fn coords(&self) -> Vec<(f32, f32, f32)> {
        self.inner
            .atoms
            .iter()
            .map(|a| (a.coords[0], a.coords[1], a.coords[2]))
            .collect()
    }

    fn color_features(&self) -> Vec<(&'static str, f32, f32, f32)> {
        let cff = ColorForceField::implicit_mills_dean();
        let feats = if self.inner.color_features.is_empty() {
            perceive_color_features(&self.inner, &cff)
        } else {
            self.inner.color_features.clone()
        };
        feats
            .into_iter()
            .map(|f| (f.color_type.name(), f.coords[0], f.coords[1], f.coords[2]))
            .collect()
    }

    fn __repr__(&self) -> String {
        format!(
            "Molecule(name='{}', heavy_atoms={})",
            self.inner.name,
            self.inner.heavy_atom_count()
        )
    }
}

#[pyclass(name = "AlignResult")]
pub struct PyAlignResult {
    #[pyo3(get)]
    pub shape_tanimoto: f32,
    #[pyo3(get)]
    pub color_tanimoto: f32,
    #[pyo3(get)]
    pub tanimoto_combo: f32,
    #[pyo3(get)]
    pub ref_tversky_combo: f32,
    #[pyo3(get)]
    pub fit_tversky_combo: f32,
    #[pyo3(get)]
    pub shape_overlap: f32,
    #[pyo3(get)]
    pub color_overlap: f32,
    #[pyo3(get)]
    pub clash_score: f32,
    #[pyo3(get)]
    pub iterations: u32,
    #[pyo3(get)]
    pub aligned_molecule: PyMolecule,
}

#[pymethods]
impl PyAlignResult {
    fn __repr__(&self) -> String {
        format!(
            "AlignResult(tanimoto_combo={:.4}, shape={:.4}, color={:.4})",
            self.tanimoto_combo, self.shape_tanimoto, self.color_tanimoto
        )
    }
}

#[pyclass(name = "ScreenHit")]
#[derive(Clone)]
pub struct PyScreenHit {
    #[pyo3(get)]
    pub rank: usize,
    #[pyo3(get)]
    pub conf_name: String,
    #[pyo3(get)]
    pub mol_name: String,
    #[pyo3(get)]
    pub query_name: String,
    #[pyo3(get)]
    pub tanimoto_combo: f32,
    #[pyo3(get)]
    pub shape_tanimoto: f32,
    #[pyo3(get)]
    pub color_tanimoto: f32,
    #[pyo3(get)]
    pub ref_tversky_combo: f32,
    #[pyo3(get)]
    pub fit_tversky_combo: f32,
    #[pyo3(get)]
    pub clash_score: f32,
    #[pyo3(get)]
    pub rank_score: f32,
}

#[pymethods]
impl PyScreenHit {
    fn __repr__(&self) -> String {
        format!(
            "ScreenHit(rank={}, name='{}', combo={:.4}, shape={:.4}, color={:.4})",
            self.rank, self.conf_name, self.tanimoto_combo, self.shape_tanimoto, self.color_tanimoto
        )
    }
}

#[pyclass(name = "EnrichmentMetrics")]
#[derive(Clone)]
pub struct PyEnrichmentMetrics {
    #[pyo3(get)]
    pub total: usize,
    #[pyo3(get)]
    pub actives: usize,
    #[pyo3(get)]
    pub decoys: usize,
    #[pyo3(get)]
    pub roc_auc: f64,
    #[pyo3(get)]
    pub bedroc_20: f64,
    #[pyo3(get)]
    pub bedroc_80_5: f64,
    #[pyo3(get)]
    pub ef_0_5: f64,
    #[pyo3(get)]
    pub ef_1: f64,
    #[pyo3(get)]
    pub ef_5: f64,
    #[pyo3(get)]
    pub ef_10: f64,
}

#[pymethods]
impl PyEnrichmentMetrics {
    fn __repr__(&self) -> String {
        format!(
            "EnrichmentMetrics(roc_auc={:.4}, bedroc_20={:.4}, ef_1={:.2}x, ef_5={:.2}x)",
            self.roc_auc, self.bedroc_20, self.ef_1, self.ef_5
        )
    }
}

#[pyclass(name = "Database")]
pub struct PyDatabase {
    store: ProdbStore,
}

#[pymethods]
impl PyDatabase {
    /// Stream-build a `.prodb` v2 database from one or more SDF/MOL2 files (supports `.gz`, constant RAM).
    #[staticmethod]
    #[pyo3(signature = (input_paths, output_path, uniform_carbon = false, chunk_size = 10000))]
    fn build(
        input_paths: Vec<String>,
        output_path: &str,
        uniform_carbon: bool,
        chunk_size: usize,
    ) -> PyResult<u64> {
        let params = ScoringParams {
            radii_mode: if uniform_carbon {
                RadiiMode::UniformCarbon
            } else {
                RadiiMode::Bondi
            },
            ..ScoringParams::default()
        };
        let mut builder = ProdbStreamBuilder::new(params, output_path).map_err(to_py_err)?;
        for p in &input_paths {
            stream_molecules_file(p, chunk_size, |chunk| {
                builder.push_molecules_parallel(chunk)?;
                Ok(())
            })
            .map_err(to_py_err)?;
        }
        let stats = builder.finish(output_path).map_err(to_py_err)?;
        Ok(stats.num_conformers)
    }

    #[staticmethod]
    fn open(path: &str) -> PyResult<Self> {
        let store = ProdbStore::open(path).map_err(to_py_err)?;
        Ok(Self { store })
    }

    #[getter]
    fn num_conformers(&self) -> usize {
        self.store.len()
    }

    #[getter]
    fn num_molecules(&self) -> u64 {
        self.store.header().num_molecules
    }

    #[pyo3(signature = (query, top_k = 100, metric = "tanimoto_combo", opt_mode = "combo", starts = 4, min_score = 0.0, best_per_mol = true, receptor_path = None, pocket_cutoff = 6.0, clash_weight = 0.5))]
    #[allow(clippy::too_many_arguments)]
    fn screen(
        &self,
        py: Python<'_>,
        query: &PyMolecule,
        top_k: usize,
        metric: &str,
        opt_mode: &str,
        starts: usize,
        min_score: f32,
        best_per_mol: bool,
        receptor_path: Option<&str>,
        pocket_cutoff: f32,
        clash_weight: f32,
    ) -> PyResult<Vec<PyScreenHit>> {
        let st = self.store.stats();
        let scoring = ScoringParams {
            radii_mode: st.radii_mode,
            gaussian_p: st.gaussian_p,
            ..ScoringParams::default()
        };
        let q_rep = ConformerRep::from_molecule(&query.inner, &scoring).map_err(to_py_err)?;
        let excl = match receptor_path {
            Some(rp) => {
                let ev = ExclusionVolume::from_receptor_file(rp, &query.inner, pocket_cutoff)
                    .map_err(to_py_err)?;
                Some(vec![if ev.is_empty() {
                    None
                } else {
                    Some(ev.to_canonical(&q_rep.orig_to_canonical))
                }])
            }
            None => None,
        };
        let cfg = ScreenConfig {
            align: AlignConfig {
                opt_mode: parse_opt_mode(opt_mode)?,
                starts: parse_starts(starts)?,
                rank_metric: parse_metric(metric)?,
                clash_weight: if receptor_path.is_some() {
                    clash_weight
                } else {
                    0.0
                },
                scoring,
                ..AlignConfig::default()
            },
            top_k,
            min_score,
            best_per_mol,
            use_cauchy_schwarz_prefilter: true,
            consensus: ConsensusMode::Max,
        };

        let report = py.allow_threads(|| {
            screen_prodb_multi(std::slice::from_ref(&q_rep), excl.as_deref(), &self.store, &cfg)
        });
        Ok(report.hits.into_iter().map(hit_to_py).collect())
    }

    #[pyo3(signature = (queries, top_k = 100, metric = "tanimoto_combo", opt_mode = "combo", starts = 4, min_score = 0.0, best_per_mol = true, consensus = "max"))]
    #[allow(clippy::too_many_arguments)]
    fn screen_multi(
        &self,
        py: Python<'_>,
        queries: Vec<PyMolecule>,
        top_k: usize,
        metric: &str,
        opt_mode: &str,
        starts: usize,
        min_score: f32,
        best_per_mol: bool,
        consensus: &str,
    ) -> PyResult<Vec<PyScreenHit>> {
        let st = self.store.stats();
        let scoring = ScoringParams {
            radii_mode: st.radii_mode,
            gaussian_p: st.gaussian_p,
            ..ScoringParams::default()
        };
        let q_reps: Vec<ConformerRep> = queries
            .iter()
            .map(|q| ConformerRep::from_molecule(&q.inner, &scoring))
            .collect::<pandarocs_core::Result<Vec<_>>>()
            .map_err(to_py_err)?;

        let cfg = ScreenConfig {
            align: AlignConfig {
                opt_mode: parse_opt_mode(opt_mode)?,
                starts: parse_starts(starts)?,
                rank_metric: parse_metric(metric)?,
                scoring,
                ..AlignConfig::default()
            },
            top_k,
            min_score,
            best_per_mol,
            use_cauchy_schwarz_prefilter: true,
            consensus: parse_consensus(consensus)?,
        };

        let report = py.allow_threads(|| screen_prodb_multi(&q_reps, None, &self.store, &cfg));
        Ok(report.hits.into_iter().map(hit_to_py).collect())
    }
}

fn hit_to_py(h: pandarocs_core::ScreenHit) -> PyScreenHit {
    PyScreenHit {
        rank: h.rank,
        conf_name: h.conf_name,
        mol_name: h.mol_name,
        query_name: h.query_name,
        tanimoto_combo: h.scores.tanimoto_combo,
        shape_tanimoto: h.scores.shape_tanimoto,
        color_tanimoto: h.scores.color_tanimoto,
        ref_tversky_combo: h.scores.ref_tversky_combo,
        fit_tversky_combo: h.scores.fit_tversky_combo,
        clash_score: h.scores.clash_score,
        rank_score: h.rank_score,
    }
}

#[pyfunction]
#[pyo3(signature = (query, fit, opt_mode = "combo", starts = 4))]
fn align(
    py: Python<'_>,
    query: &PyMolecule,
    fit: &PyMolecule,
    opt_mode: &str,
    starts: usize,
) -> PyResult<PyAlignResult> {
    let cfg = AlignConfig {
        opt_mode: parse_opt_mode(opt_mode)?,
        starts: parse_starts(starts)?,
        ..AlignConfig::default()
    };
    let (res, aligned) =
        py.allow_threads(|| align_molecules(&query.inner, &fit.inner, &cfg)).map_err(to_py_err)?;
    Ok(PyAlignResult {
        shape_tanimoto: res.scores.shape_tanimoto,
        color_tanimoto: res.scores.color_tanimoto,
        tanimoto_combo: res.scores.tanimoto_combo,
        ref_tversky_combo: res.scores.ref_tversky_combo,
        fit_tversky_combo: res.scores.fit_tversky_combo,
        shape_overlap: res.scores.shape_overlap,
        color_overlap: res.scores.color_overlap,
        clash_score: res.scores.clash_score,
        iterations: res.iterations,
        aligned_molecule: PyMolecule { inner: aligned },
    })
}

#[pyfunction]
fn compute_enrichment(scored: Vec<(f32, bool)>) -> PyEnrichmentMetrics {
    let m = core_compute_enrichment(&scored);
    PyEnrichmentMetrics {
        total: m.total,
        actives: m.actives,
        decoys: m.decoys,
        roc_auc: m.roc_auc,
        bedroc_20: m.bedroc_20,
        bedroc_80_5: m.bedroc_80_5,
        ef_0_5: m.ef_0_5,
        ef_1: m.ef_1,
        ef_5: m.ef_5,
        ef_10: m.ef_10,
    }
}

#[pyclass(name = "PotencyPrediction")]
#[derive(Clone)]
pub struct PyPotencyPrediction {
    #[pyo3(get)]
    pub name: String,
    #[pyo3(get)]
    pub pred_pic50: f32,
    #[pyo3(get)]
    pub uncertainty_pic50: f32,
    #[pyo3(get)]
    pub pred_ic50_nm: f64,
    #[pyo3(get)]
    pub pred_ic50_display: String,
    #[pyo3(get)]
    pub pred_dg_kcal: f32,
    #[pyo3(get)]
    pub nearest_train_name: String,
    #[pyo3(get)]
    pub nearest_train_combo: f32,
    #[pyo3(get)]
    pub applicability: String,
}

#[pymethods]
impl PyPotencyPrediction {
    fn __repr__(&self) -> String {
        format!(
            "PotencyPrediction(name='{}', pIC50={:.2}±{:.2}, IC50={}, AD='{}')",
            self.name,
            self.pred_pic50,
            self.uncertainty_pic50,
            self.pred_ic50_display,
            self.applicability
        )
    }
}

#[pyclass(name = "QsarModel")]
pub struct PyQsarModel {
    inner: QsarModel,
}

#[pymethods]
impl PyQsarModel {
    #[staticmethod]
    #[pyo3(signature = (train_molecules, tag = None, opt_mode = "combo"))]
    fn fit(
        py: Python<'_>,
        train_molecules: Vec<PyMolecule>,
        tag: Option<String>,
        opt_mode: &str,
    ) -> PyResult<Self> {
        let mode = parse_opt_mode(opt_mode)?;
        let mols: Vec<Molecule> = train_molecules.into_iter().map(|m| m.inner).collect();
        let scoring = ScoringParams::default();
        let inner = py
            .allow_threads(|| QsarModel::fit_from_molecules(&mols, tag.as_deref(), &scoring, mode))
            .map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn loo_q2(&self) -> f64 {
        self.inner.cv_metrics.loo_q2
    }

    #[getter]
    fn loo_rmse(&self) -> f64 {
        self.inner.cv_metrics.loo_rmse
    }

    #[getter]
    fn spearman_rho(&self) -> f64 {
        self.inner.cv_metrics.spearman_rho
    }

    fn predict(
        &self,
        py: Python<'_>,
        candidates: Vec<PyMolecule>,
    ) -> PyResult<Vec<PyPotencyPrediction>> {
        let mols: Vec<Molecule> = candidates.into_iter().map(|m| m.inner).collect();
        let preds = py
            .allow_threads(|| self.inner.predict_molecules(&mols, None))
            .map_err(to_py_err)?;
        Ok(preds
            .into_iter()
            .map(|p| PyPotencyPrediction {
                name: p.name,
                pred_pic50: p.pred_pic50,
                uncertainty_pic50: p.uncertainty_pic50,
                pred_ic50_nm: p.pred_ic50_nm,
                pred_ic50_display: p.pred_ic50_display,
                pred_dg_kcal: p.pred_dg_kcal,
                nearest_train_name: p.nearest_train_name,
                nearest_train_combo: p.nearest_train_combo,
                applicability: p.applicability.as_str().to_string(),
            })
            .collect())
    }
}

#[pyfunction]
fn simd_backend() -> &'static str {
    active_simd_backend()
}

#[pymodule]
fn _pandarocs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMolecule>()?;
    m.add_class::<PyAlignResult>()?;
    m.add_class::<PyScreenHit>()?;
    m.add_class::<PyEnrichmentMetrics>()?;
    m.add_class::<PyPotencyPrediction>()?;
    m.add_class::<PyQsarModel>()?;
    m.add_class::<PyDatabase>()?;
    m.add_function(wrap_pyfunction!(align, m)?)?;
    m.add_function(wrap_pyfunction!(compute_enrichment, m)?)?;
    m.add_function(wrap_pyfunction!(simd_backend, m)?)?;
    Ok(())
}
