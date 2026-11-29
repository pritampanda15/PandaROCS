use pandarocs_core::{
    active_simd_backend, align_molecules, parse_mol2, parse_sdf, perceive_color_features,
    read_molecules_file, screen_prodb, write_sdf, AlignConfig, ColorForceField, ConformerRep,
    Molecule, MultiStart, OptMode, ProdbBuilder, ProdbStore, RadiiMode, ScoreMetric, ScoringParams,
    ScreenConfig,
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
    /// Load all molecules from an SDF or MOL2 file (supports .gz).
    #[staticmethod]
    fn from_file(path: &str) -> PyResult<Vec<PyMolecule>> {
        let mols = read_molecules_file(path).map_err(to_py_err)?;
        Ok(mols.into_iter().map(|inner| PyMolecule { inner }).collect())
    }

    /// Parse molecules from an SDF text string.
    #[staticmethod]
    fn from_sdf_str(sdf: &str) -> PyResult<Vec<PyMolecule>> {
        let mols = parse_sdf(sdf).map_err(to_py_err)?;
        Ok(mols.into_iter().map(|inner| PyMolecule { inner }).collect())
    }

    /// Parse molecules from a Tripos MOL2 text string.
    #[staticmethod]
    fn from_mol2_str(mol2: &str) -> PyResult<Vec<PyMolecule>> {
        let mols = parse_mol2(mol2).map_err(to_py_err)?;
        Ok(mols.into_iter().map(|inner| PyMolecule { inner }).collect())
    }

    /// Serialize this molecule to an SDF V2000 string.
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

    /// Return 3D atom coordinates as a list of (x, y, z) tuples.
    fn coords(&self) -> Vec<(f32, f32, f32)> {
        self.inner
            .atoms
            .iter()
            .map(|a| (a.coords[0], a.coords[1], a.coords[2]))
            .collect()
    }

    /// Perceive and return ROCS Implicit Mills-Dean pharmacophore features as (type_name, x, y, z).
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

/// Result of aligning a fit molecule onto a query molecule.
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

/// A single ranked virtual screening hit from `Database.screen()`.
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

/// Memory-mapped `.prodb` binary conformer database for multi-million conformer screening.
#[pyclass(name = "Database")]
pub struct PyDatabase {
    store: ProdbStore,
}

#[pymethods]
impl PyDatabase {
    /// Build a `.prodb` database from one or more SDF/MOL2 files (supports `.gz`).
    #[staticmethod]
    #[pyo3(signature = (input_paths, output_path, uniform_carbon = false))]
    fn build(input_paths: Vec<String>, output_path: &str, uniform_carbon: bool) -> PyResult<u64> {
        let params = ScoringParams {
            radii_mode: if uniform_carbon {
                RadiiMode::UniformCarbon
            } else {
                RadiiMode::Bondi
            },
            ..ScoringParams::default()
        };
        let mut builder = ProdbBuilder::new(params);
        for p in &input_paths {
            let mols = read_molecules_file(p).map_err(to_py_err)?;
            builder.push_molecules_parallel(&mols);
        }
        let stats = builder.write_to_file(output_path).map_err(to_py_err)?;
        Ok(stats.num_conformers)
    }

    /// Open an existing `.prodb` file via zero-copy OS memory mapping.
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

    /// Screen a query molecule across all CPU cores (releases the Python GIL!).
    #[pyo3(signature = (query, top_k = 100, metric = "tanimoto_combo", opt_mode = "combo", starts = 4, min_score = 0.0, best_per_mol = true))]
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
    ) -> PyResult<Vec<PyScreenHit>> {
        let st = self.store.stats();
        let scoring = ScoringParams {
            radii_mode: st.radii_mode,
            gaussian_p: st.gaussian_p,
            ..ScoringParams::default()
        };
        let q_rep = ConformerRep::from_molecule(&query.inner, &scoring).map_err(to_py_err)?;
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
        };

        let report = py.allow_threads(|| screen_prodb(&q_rep, &self.store, &cfg));
        Ok(report
            .hits
            .into_iter()
            .map(|h| PyScreenHit {
                rank: h.rank,
                conf_name: h.conf_name,
                mol_name: h.mol_name,
                tanimoto_combo: h.scores.tanimoto_combo,
                shape_tanimoto: h.scores.shape_tanimoto,
                color_tanimoto: h.scores.color_tanimoto,
                ref_tversky_combo: h.scores.ref_tversky_combo,
                fit_tversky_combo: h.scores.fit_tversky_combo,
                rank_score: h.rank_score,
            })
            .collect())
    }
}

/// Pairwise 3D shape + pharmacophore alignment of `fit` onto `query`.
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
        iterations: res.iterations,
        aligned_molecule: PyMolecule { inner: aligned },
    })
}

/// Returns the active hardware SIMD backend string (e.g., ARM64 NEON or x86_64 AVX2+FMA).
#[pyfunction]
fn simd_backend() -> &'static str {
    active_simd_backend()
}

#[pymodule]
fn _pandarocs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyMolecule>()?;
    m.add_class::<PyAlignResult>()?;
    m.add_class::<PyScreenHit>()?;
    m.add_class::<PyDatabase>()?;
    m.add_function(wrap_pyfunction!(align, m)?)?;
    m.add_function(wrap_pyfunction!(simd_backend, m)?)?;
    Ok(())
}
