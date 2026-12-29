from io import StringIO
import json
import math
from pathlib import Path
import numpy as np
from ase import Atoms
from ase.data import covalent_radii
from ase.geometry import find_mic
from scipy.optimize import linear_sum_assignment
SITE_FILE = 'vacancy_site.json'
def normalize_site(value):
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError('vacancy_site must be an object')
    allowed = {'center_fractional', 'radius', 'height', 'neighbor_radius', 'mapping_tolerance'}
    if set(value) - allowed:
        raise ValueError(f'Unknown vacancy_site keys: {sorted(set(value) - allowed)}')
    result = {'radius': 1.5, 'height': 4.0, 'neighbor_radius': 3.0,
              'mapping_tolerance': 0.75, **value}
    center = result.get('center_fractional')
    if (not isinstance(center, (list, tuple)) or len(center) != 3 or
            any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in center)):
        raise ValueError('vacancy_site.center_fractional must contain three finite numbers')
    for key in ('radius', 'height', 'neighbor_radius', 'mapping_tolerance'):
        x = result[key]
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0:
            raise ValueError(f'vacancy_site.{key} must be finite and positive')
    if result['neighbor_radius'] < result['radius']:
        raise ValueError('vacancy_site.neighbor_radius must be >= radius')
    return result

def as_atoms(structure):
    if isinstance(structure, Atoms):
        return structure
    return Atoms([a[3] for a in structure.all], scaled_positions=[a[:3] for a in structure.all],
                 cell=structure.vector, pbc=(True, True, False))

def block_atoms(block):
    from .arc_geometry import iter_arc_frames
    return next(iter_arc_frames(StringIO(''.join(block)))).atoms

class VacancySite:
    def __init__(self, record):
        self.record = record
        self.options = normalize_site(record['options'])
        self.reference = Atoms(record['symbols'], positions=record['positions'], cell=record['cell'],
                               pbc=(True, True, False))
        self.center = np.asarray(self.options['center_fractional']) @ self.reference.cell.array
        self.normal = np.cross(self.reference.cell[0], self.reference.cell[1])
        self.normal /= np.linalg.norm(self.normal)

    def mic(self, vectors, cell):
        return find_mic(np.asarray(vectors).reshape(-1, 3), cell, pbc=(True, True, False))[0].reshape(np.shape(vectors))

    def identify(self, structure):
        atoms = as_atoms(structure)
        if not np.allclose(atoms.cell, self.reference.cell, atol=1e-5):
            raise ValueError('vacancy substrate cell changed')
        used, shifts = [], []
        for number in np.unique(self.reference.numbers):
            ri = np.flatnonzero(self.reference.numbers == number)
            ai = np.flatnonzero(atoms.numbers == number)
            if len(ai) < len(ri):
                raise ValueError('vacancy substrate composition changed')
            delta = self.mic(atoms.positions[ai][None] - self.reference.positions[ri][:, None], atoms.cell)
            cost = np.linalg.norm(delta, axis=-1)
            rows, cols = linear_sum_assignment(cost)
            if cost[rows, cols].max() > self.options['mapping_tolerance']:
                raise ValueError('vacancy substrate mapping needs review')
            used.extend(ai[cols].tolist())
            if number == 26:
                for r, c in zip(rows, cols):
                    distance = np.linalg.norm(self.mic(self.reference.positions[ri[r]] - self.center, atoms.cell))
                    if distance <= 3.0:
                        shifts.append(delta[r, c])
        center = self.center + (np.mean(shifts, axis=0) if shifts else 0)
        return atoms, sorted(set(range(len(atoms))) - set(used)), center

    def within(self, atoms, positions, radius, center=None):
        vectors = np.asarray(positions).reshape(-1, 3) - (self.center if center is None else center)
        dz = vectors @ self.normal
        lateral = self.mic(vectors - dz[:, None] * self.normal, atoms.cell)
        return (np.linalg.norm(lateral, axis=1) <= radius) & (np.abs(dz) <= self.options['height'])

    def accepts(self, structure, active=None):
        try:
            atoms, ads, center = self.identify(structure)
            if not ads:
                return False
            heavy = [i for i in ads if atoms.numbers[i] != 1] or ads
            anchors = heavy if active is None else [i for i in active if i in ads and atoms.numbers[i] != 1]
            if active is not None and not anchors:
                anchors = [i for i in active if i in ads]
            return bool(anchors and
                        self.within(atoms, atoms.positions[anchors], self.options['radius'], center).any() and
                        self.within(atoms, atoms.positions[heavy], self.options['neighbor_radius'], center).all())
        except ValueError:
            return False

    def sites(self, slab, sites, *, core=True, add_center=False):
        atoms = as_atoms(slab)
        _, _, center = self.identify(atoms)
        radius = self.options['radius' if core else 'neighbor_radius']
        result = [list(s) for s in sites if self.within(atoms, [np.asarray(s[:3]) @ atoms.cell.array], radius, center)[0]]
        if add_center:
            # Placement adds its own adsorption height. Use local top Fe height,
            # since the missing lattice C may lie below its coordinating Fe.
            position = center.copy()
            near = self.within(atoms, atoms.positions, self.options['neighbor_radius'], center)
            heights = atoms.positions[near & (atoms.numbers == 26)] @ self.normal
            if len(heights):
                position += (max(heights) - position @ self.normal) * self.normal
            result.insert(0, (position @ np.linalg.inv(atoms.cell.array)).tolist())
        return result

    def active_atoms(self, initial, final):
        a, b = as_atoms(initial), as_atoms(final)
        if len(a) != len(b) or not np.array_equal(a.numbers, b.numbers) or not np.allclose(a.cell, b.cell):
            return []
        _, ads, _ = self.identify(a)
        if not ads:
            return []
        cutoff = 1.2 * (covalent_radii[a.numbers][:, None] + covalent_radii[a.numbers][None, :])
        da = np.linalg.norm(self.mic(a.positions[:, None] - a.positions[None, :], a.cell), axis=-1)
        db = np.linalg.norm(self.mic(b.positions[:, None] - b.positions[None, :], b.cell), axis=-1)
        changed = (da < cutoff) != (db < cutoff)
        # Chemical bond changes take precedence over accompanying changes in
        # adsorption geometry, so a nearby spectator cannot select a remote reaction.
        chemical = changed[np.ix_(ads, ads)]
        active = [ads[i] for i in range(len(ads)) if chemical[i].any()]
        if not active:
            active = [i for i in ads if changed[i].any()]
        if not active:
            # Diffusion can preserve bonding topology between equivalent sites.
            move = np.linalg.norm(self.mic(b.positions - a.positions, a.cell), axis=-1)
            active = [i for i in ads if move[i] > 0.25]
        return active

    def pair(self, initial, final):
        try:
            active = self.active_atoms(initial, final)
            return bool(active and self.accepts(initial, active) and self.accepts(final, active))
        except ValueError:
            return False

def find_site(path):
    path = Path(path).resolve()
    for parent in (path, *path.parents):
        record = parent / SITE_FILE
        if record.is_file():
            return VacancySite(json.loads(record.read_text()))
    return None

def ts_locality_issues(ts_arc, endpoint):
    site = find_site(Path(ts_arc).parent)
    if site is None:
        return []
    from .arc_geometry import iter_arc_frames
    try:
        ts = next(iter_arc_frames(ts_arc)).atoms
        frames = list(iter_arc_frames(endpoint))
        if len(frames) != 2:
            raise ValueError('local TS validation requires two mapped endpoints')
        active = site.active_atoms(frames[0].atoms, frames[1].atoms)
        if not site.pair(frames[0].atoms, frames[1].atoms) or not site.accepts(ts, active):
            raise ValueError('reaction center outside vacancy or substrate mapping needs review')
    except (OSError, ValueError) as exc:
        return [{'status': 'vacancy_locality', 'source_arc': str(ts_arc), 'error': str(exc)}]
    return []
