from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import math
from ase import Atoms
from ase.geometry import cellpar_to_cell
from .structure_filter import DEFAULT_OVERLAP_FACTOR, find_overlaps
@lru_cache(maxsize=128)
def _arc_cell(parameters):
    return cellpar_to_cell(parameters)

@dataclass
class ArcFrame:
    index: int
    header_id: str
    energy: float | None
    line: int
    atoms: Atoms | None
    error: str | None = None
def iter_arc_frames(path, pbc=(True, True, False), errors="raise"):
    """Read all LASP frames, preserving frame order and original atom indices.

    Strict by default. With errors="yield", return an ArcFrame with ``error``
    and no atoms for each malformed frame, then resume at the next header.
    Empty archives produce an error record with index 0 (not an actual frame).
    """
    if errors not in ("raise", "yield"):
        raise ValueError("errors must be 'raise' or 'yield'")
    if hasattr(path, 'read'):
        yield from _iter_arc_lines(path, pbc, errors)
    else:
        with Path(path).open() as stream:
            yield from _iter_arc_lines(stream, pbc, errors)

def _parse_arc_frame(index, line_number, lines, pbc, complete, errors):
    header = lines[0].split()
    identifier = header[1] if len(header) > 1 else ''
    energy = None
    try:
        if not complete:
            raise ValueError(f"truncated or unterminated ARC frame at line {line_number}")
        if len(header) < 4:
            raise ValueError(f"invalid Energy header at line {line_number}")
        energy = float(header[3])
        if not math.isfinite(energy):
            raise ValueError(f"non-finite energy at line {line_number}")
        cell, symbols, positions = None, [], []
        for offset, text in enumerate(lines[1:], 1):
            tokens = text.split()
            if not tokens or text.lstrip().startswith('!') or tokens[0].lower() == 'end':
                continue
            try:
                if tokens[0] == 'PBC':
                    if len(tokens) < 7:
                        raise ValueError('incomplete cell')
                    cell = _arc_cell(tuple(float(v) for v in tokens[1:7]))
                else:
                    if len(tokens) < 5 or tokens[4] != 'CORE':
                        raise ValueError('invalid atom record')
                    coordinates = [float(v) for v in tokens[1:4]]
                    if not all(math.isfinite(v) for v in coordinates):
                        raise ValueError('non-finite atomic coordinates')
                    symbols.append(tokens[0]); positions.append(coordinates)
            except (ValueError, KeyError, TypeError, AssertionError) as exc:
                raise ValueError(f"line {line_number + offset}: {exc}") from exc
        if not symbols or cell is None:
            raise ValueError(f"empty frame or missing cell at line {line_number}")
        atoms = Atoms(symbols, positions=positions, cell=cell, pbc=pbc)
        return ArcFrame(index, identifier, energy, line_number, atoms)
    except (ValueError, KeyError, IndexError, TypeError, AssertionError) as exc:
        if errors == 'raise':
            raise ValueError(f"frame {index}: {exc}") from exc
        return ArcFrame(index, identifier, energy if energy is not None and math.isfinite(energy) else None, line_number, None, str(exc))

def _iter_arc_lines(lines, pbc, errors):
    active, count, start = None, 0, 0
    for number, text in enumerate(lines, 1):
        tokens = text.split(None, 1)
        if tokens and tokens[0] == 'Energy':
            if active is not None:
                yield _parse_arc_frame(count, start, active, pbc, False, errors)
            count += 1; start = number; active = [text]
        elif active is not None:
            active.append(text)
            if tokens and tokens[0].lower() == 'end':
                yield _parse_arc_frame(count, start, active, pbc, True, errors)
                active = None
    if active is not None:
        yield _parse_arc_frame(count, start, active, pbc, False, errors)
    if count == 0:
        if errors == 'raise':
            raise ValueError('no ARC Energy frames')
        yield ArcFrame(0, '', None, 1, None, 'no ARC Energy frames')

def overlap_records(atoms, factor=DEFAULT_OVERLAP_FACTOR):
    """JSON-safe distances with one-based indices in original ARC atom order."""
    pairs = find_overlaps(atoms, factor)
    if not pairs:
        return []
    symbols = atoms.get_chemical_symbols() if isinstance(atoms, Atoms) else [a[3] for a in atoms.all]
    return [{"atom_i": i + 1, "atom_j": j + 1, "element_i": symbols[i], "element_j": symbols[j],
             "distance_A": distance, "threshold_A": threshold, "radius_sum_ratio": distance * factor / threshold}
            for i, j, distance, threshold in pairs]

def arc_geometry_issues(path, factor=DEFAULT_OVERLAP_FACTOR):
    """Return bad-frame/error records for a TS or its endpoint ARC file."""
    if factor is None:
        return []
    issues = []
    try:
        for frame in iter_arc_frames(path):
            pairs = overlap_records(frame.atoms, factor)
            if pairs:
                issues.append({"source_arc": str(path), "frame": frame.index, "energy_eV": frame.energy,
                               "overlaps": pairs, "status": "overlap"})
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        issues.append({"source_arc": str(path), "status": "parse_error", "error": str(exc)})
    return issues

def ts_geometry_issues(ts_arc, endpoint_arc=None, factor=DEFAULT_OVERLAP_FACTOR):
    """Check the TS and available endpoints; an absent endpoint stays unknown."""
    issues = arc_geometry_issues(ts_arc, factor)
    endpoint = Path(endpoint_arc) if endpoint_arc else Path(ts_arc).parent / 'uncm.arc'
    if endpoint_arc is None and not endpoint.is_file():
        endpoint = Path(ts_arc).parent / 'reaction.arc'
    if endpoint.is_file():
        issues.extend(arc_geometry_issues(endpoint, factor))
    from .vacancy import ts_locality_issues
    issues.extend(ts_locality_issues(ts_arc, endpoint))
    return issues
