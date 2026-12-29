"""Batched HPNN and TurboMACE inference."""
from .backends import create_engine
from . import geometry
from .ordering import AtomOrder, ELEMENT_ORDER, order_atoms
from .lasp_output import write_lasp
from .catpipe_output import CatPipeOutput, export_catpipe
from .engine import Engine, Prediction, Structure

from .hpnn2 import HPNN2Engine
from .pairing import ReactionPair
from .transfer import TransferPair, TransferOutput
from .frequency import FrequencyResult
from .dimer import DimerResult
from .connectivity import ConnectivityResult, Endpoint
from .path import PreparedPath
from .neb import NEBResult
from .auto_ts import AutoTSResult
from .workflow import DissociationRun
from .relax import Relaxation
from .tensors import TensorBatch, TensorPrediction

__all__ = ["create_engine", "HPNN2Engine", "DissociationRun", "ReactionPair", "detect_surface_region", "TransferPair", "TransferOutput", "geometry", "AtomOrder", "ELEMENT_ORDER", "order_atoms", "CatPipeOutput", "export_catpipe", "write_lasp", "AutoTSResult", "PreparedPath", "ConnectivityResult", "Endpoint", "NEBResult", "DimerResult", "FrequencyResult", "Relaxation", "TensorBatch", "TensorPrediction", "Engine", "Prediction", "Structure"]


def detect_surface_region(atoms, *, symprec=1e-3):
    """Detect the in-plane translation basis without changing the simulation cell."""
    from ._chem.surface_periodicity import detect_surface_region as detect
    return detect(atoms, symprec=symprec)
