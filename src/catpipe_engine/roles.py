"""Adsorbate membership follows ASE slicing, including stable element sorting."""
import numpy as np

from .constraints import _indices
from .ordering import AtomOrder

MASK = "catpipe_ads"


def mark(frame, indices):
    ids = _indices(indices, len(frame), "adsorbate indices")
    if not len(ids):
        raise ValueError("Empty adsorbate selection")
    mask = np.zeros(len(frame), dtype=bool)
    mask[ids] = True
    frame.set_array(MASK, mask)


def selected(frame):
    mask = getattr(frame, "arrays", {}).get(MASK)
    if mask is not None:
        return np.flatnonzero(mask).tolist()
    return None


def grouped(frame, ids=None):
    """Map ASE indices to the ARC reader's first-occurrence element blocks."""
    if ids is None:
        ids = selected(frame)
    if ids is None:
        return None
    symbols = frame.get_chemical_symbols()
    return AtomOrder.from_symbols(symbols, tuple(dict.fromkeys(symbols))).indices(ids).tolist()
