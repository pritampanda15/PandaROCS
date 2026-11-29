from typing import List, Tuple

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
    iterations: int
    aligned_molecule: Molecule

class ScreenHit:
    rank: int
    conf_name: str
    mol_name: str
    tanimoto_combo: float
    shape_tanimoto: float
    color_tanimoto: float
    ref_tversky_combo: float
    fit_tversky_combo: float
    rank_score: float

class Database:
    @staticmethod
    def build(
        input_paths: List[str], output_path: str, uniform_carbon: bool = False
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
    ) -> List[ScreenHit]: ...

def align(
    query: Molecule,
    fit: Molecule,
    opt_mode: str = "combo",
    starts: int = 4,
) -> AlignResult: ...

def simd_backend() -> str: ...
