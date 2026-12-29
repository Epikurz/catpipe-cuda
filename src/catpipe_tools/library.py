"""Each process pins a complete chemistry library revision until it edits it."""
import os
from pathlib import Path

BUILTIN = Path(__file__).resolve().parents[1] / "catpipe_engine" / "_chem"


def home():
    return Path(os.environ.get("CATPIPE_LIBRARY", "~/.local/share/catpipe-cuda/library")).expanduser().resolve()


def current():
    pinned = os.environ.get("CATPIPE_LIBRARY_REVISION")
    if pinned:
        return BUILTIN if pinned == "builtin" else Path(pinned).expanduser().resolve()
    pointer = home() / "CURRENT"
    if not pointer.exists():
        return BUILTIN
    version = pointer.read_text().strip()
    if not version.startswith("rev-") or Path(version).name != version:
        raise ValueError("Invalid ads library revision")
    return home() / version


active = current()


class LibraryFile(os.PathLike):
    """Keep imported defaults usable after an edit in the same menu session."""
    def __init__(self, name):
        self.name = name

    @property
    def parent(self):
        return active

    def __fspath__(self):
        return str(active / self.name)

    __str__ = __fspath__

    def read_text(self, *args, **kwargs):
        return Path(self).read_text(*args, **kwargs)


ADS = LibraryFile("ads.json")
GRAPH = LibraryFile("ads_graph.json")
