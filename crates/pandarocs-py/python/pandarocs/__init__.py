"""PandaROCS: Academic 3D Gaussian shape and pharmacophore ('color') virtual screener."""

from ._pandarocs import (
    AlignResult,
    Database,
    EnrichmentMetrics,
    Molecule,
    PotencyPrediction,
    QsarModel,
    ScreenHit,
    align,
    compute_enrichment,
    simd_backend,
)
from .prep import prep_from_smiles

__all__ = [
    "AlignResult",
    "Database",
    "EnrichmentMetrics",
    "Molecule",
    "PotencyPrediction",
    "QsarModel",
    "ScreenHit",
    "align",
    "compute_enrichment",
    "prep_from_smiles",
    "simd_backend",
]
__version__ = "1.0.0"
