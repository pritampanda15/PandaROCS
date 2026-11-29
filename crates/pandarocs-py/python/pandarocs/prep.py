"""Optional RDKit ETKDGv3 conformer generator bridge: SMILES -> 3D SDF -> .prodb."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple
import tempfile

from ._pandarocs import Database


def prep_from_smiles(
    smiles_items: Iterable[Tuple[str, str]],
    output_prodb: str,
    num_confs: int = 25,
    prune_rms: float = 0.5,
    optimize_mmff: bool = True,
    seed: int = 42,
    uniform_carbon: bool = False,
) -> int:
    """Generate 3D conformer ensembles from `(name, smiles)` pairs using RDKit ETKDGv3
    and stream-index them directly into a PandaROCS `.prodb` database.

    Requires `rdkit` installed in the active Python environment (`pip install rdkit`).
    Returns the total number of conformers indexed.
    """
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
    except ImportError as exc:
        raise ImportError(
            "prep_from_smiles requires RDKit (install via `pip install rdkit` or conda-forge)."
        ) from exc

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.pruneRmsThresh = prune_rms
    params.numThreads = 0

    with tempfile.TemporaryDirectory(prefix="pandarocs_prep_") as tmpdir:
        sdf_path = Path(tmpdir) / "conformers.sdf"
        writer = Chem.SDWriter(str(sdf_path))
        for name, smi in smiles_items:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            mol_h = Chem.AddHs(mol)
            cids = list(AllChem.EmbedMultipleConfs(mol_h, numConfs=num_confs, params=params))
            if not cids:
                continue
            if optimize_mmff and AllChem.MMFFHasAllMoleculeParams(mol_h):
                AllChem.MMFFOptimizeMoleculeConfs(mol_h, numThreads=0)
            mol_no_h = Chem.RemoveHs(mol_h)
            for idx, cid in enumerate(cids):
                mol_no_h.SetProp("_Name", f"{name}_conf_{idx + 1}")
                writer.write(mol_no_h, confId=cid)
        writer.close()

        return Database.build([str(sdf_path)], output_prodb, uniform_carbon=uniform_carbon)
