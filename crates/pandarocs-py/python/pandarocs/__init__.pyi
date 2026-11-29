from typing import Iterable, List, Optional, Tuple

__version__: str

class Molecule:
    @staticmethod
    def from_file(path: str) -> List["Molecule"]: ...
    @staticmethod
    def from_sdf_str(sdf: str) -> List["Molecule"]: ...
    @staticmethod
    def from_mol2_str(mol2: str) -> List["Molecule"]: ...
    def to_sdf_str(self) -> str: ...
    @property
    def name(self) -> str: ...
    @property
    def num_atoms(self) -> int: ...
    @property
    def num_heavy_atoms(self) -> int: ...
    def coords(self) -> List[Tuple[float, float, float]]: ...
    def color_features(self) -> List[Tuple[str, float, float, float]]: ...

class AlignResult:
    shape_tanimoto: float
    color_tanimoto: float
    tanimoto_combo: float
    ref_tversky_combo: float
    fit_tversky_combo: float
    shape_overlap: float
    color_overlap: float
    clash_score: float
    iterations: int
    aligned_molecule: Molecule

class ScreenHit:
    rank: int
    conf_name: str
    mol_name: str
    query_name: str
    tanimoto_combo: float
    shape_tanimoto: float
    color_tanimoto: float
    ref_tversky_combo: float
    fit_tversky_combo: float
    clash_score: float
    rank_score: float

class EnrichmentMetrics:
    total: int
    actives: int
    decoys: int
    roc_auc: float
    bedroc_20: float
    bedroc_80_5: float
    ef_0_5: float
    ef_1: float
    ef_5: float
    ef_10: float

class PotencyPrediction:
    name: str
    pred_pic50: float
    uncertainty_pic50: float
    pred_ic50_nm: float
    pred_ic50_display: str
    pred_dg_kcal: float
    nearest_train_name: str
    nearest_train_combo: float
    applicability: str

class QsarModel:
    @staticmethod
    def fit(
        train_molecules: List[Molecule],
        tag: Optional[str] = None,
        opt_mode: str = "combo",
    ) -> "QsarModel": ...
    @property
    def loo_q2(self) -> float: ...
    @property
    def loo_rmse(self) -> float: ...
    @property
    def spearman_rho(self) -> float: ...
    def predict(self, candidates: List[Molecule]) -> List[PotencyPrediction]: ...

class Database:
    @staticmethod
    def build(
        input_paths: List[str],
        output_path: str,
        uniform_carbon: bool = False,
        chunk_size: int = 10000,
    ) -> int: ...
    @staticmethod
    def open(path: str) -> "Database": ...
    @property
    def num_conformers(self) -> int: ...
    @property
    def num_molecules(self) -> int: ...
    def screen(
        self,
        query: Molecule,
        top_k: int = 100,
        metric: str = "tanimoto_combo",
        opt_mode: str = "combo",
        starts: int = 4,
        min_score: float = 0.0,
        best_per_mol: bool = True,
        receptor_path: Optional[str] = None,
        pocket_cutoff: float = 6.0,
        clash_weight: float = 0.5,
    ) -> List[ScreenHit]: ...
    def screen_multi(
        self,
        queries: List[Molecule],
        top_k: int = 100,
        metric: str = "tanimoto_combo",
        opt_mode: str = "combo",
        starts: int = 4,
        min_score: float = 0.0,
        best_per_mol: bool = True,
        consensus: str = "max",
    ) -> List[ScreenHit]: ...

def align(
    query: Molecule,
    fit: Molecule,
    opt_mode: str = "combo",
    starts: int = 4,
) -> AlignResult: ...

def compute_enrichment(scored: List[Tuple[float, bool]]) -> EnrichmentMetrics: ...

def prep_from_smiles(
    smiles_items: Iterable[Tuple[str, str]],
    output_prodb: str,
    num_confs: int = 25,
    prune_rms: float = 0.5,
    optimize_mmff: bool = True,
    seed: int = 42,
    uniform_carbon: bool = False,
) -> int: ...

def simd_backend() -> str: ...
