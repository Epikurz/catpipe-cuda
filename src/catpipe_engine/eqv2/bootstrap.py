"""Avoid importing the unrelated training stack in a standalone CC process."""
import sys
import types
from pathlib import Path

try:
    import fairchem
except ImportError as exc:
    raise ImportError("eqv2 needs the FAIR-Chem 1.10.0 inference environment, see docs/BACKENDS.md") from exc

if "fairchem.core" not in sys.modules:
    core = types.ModuleType("fairchem.core")
    core.__path__ = [str(Path(next(iter(fairchem.__path__))) / "core")]
    core.__package__ = core.__name__
    sys.modules[core.__name__] = fairchem.core = core
    models = types.ModuleType("fairchem.core.models")
    models.__path__ = [str(Path(core.__path__[0]) / "models")]
    models.__package__ = models.__name__
    sys.modules[models.__name__] = core.models = models

from fairchem.core.models.equiformer_v2 import EquiformerV2
