from io import StringIO
import numpy as np
from ase.data import covalent_radii
from .arc_geometry import iter_arc_frames
from .bond_window import HH_LIMIT
O_VALIDATION_VERSION = 2
_H_TRANSFER_TS_BOND_FACTOR = 1.8
O_TRANSFER_KEYS = ("o_transfer_freq_min", "o_transfer_imag_noise",
                   "o_transfer_min_stretch", "o_transfer_bond_factor",
                   "o_transfer_ts_bond_factor")
def oxygen_overrides(*sources):
    return {key: source[key] for source in sources if source
            for key in O_TRANSFER_KEYS if source.get(key) is not None}

def oxygen_settings(*sources):
    settings = {"o_transfer_freq_min": -50., "o_transfer_imag_noise": 10.,
                "o_transfer_min_stretch": .05, "o_transfer_bond_factor": 1.25,
                "o_transfer_ts_bond_factor": 1.6,
                **oxygen_overrides(*sources)}
    for key, value in settings.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"{key} must be a finite number")
    if not 0 < settings["o_transfer_imag_noise"] < -settings["o_transfer_freq_min"]:
        raise ValueError("o_transfer_freq_min must be below -o_transfer_imag_noise < 0")
    if not 0 < settings["o_transfer_min_stretch"] <= 1:
        raise ValueError("o_transfer_min_stretch must be in (0, 1]")
    if not 1 <= settings["o_transfer_bond_factor"] <= 2:
        raise ValueError("o_transfer_bond_factor must be in [1, 2]")
    if not 1 <= settings["o_transfer_ts_bond_factor"] <= 2:
        raise ValueError("o_transfer_ts_bond_factor must be in [1, 2]")
    return settings

def arc_atoms(block):
    return next(iter_arc_frames(StringIO("".join(block)))).atoms

def _bonds(atoms, active, factor):
    bonds = set()
    radii = covalent_radii[atoms.numbers]
    for n, i in enumerate(active):
        for j in active[n + 1:]:
            distance = atoms.get_distance(i, j, mic=True)
            upper = factor * (radii[i] + radii[j])
            if factor == 1.15 and atoms.numbers[i] == atoms.numbers[j] == 1:
                upper = HH_LIMIT
            if .1 < distance <= upper:
                bonds.add(tuple(sorted((i, j))))
    return bonds

def oxygen_metadata(is_block, fs_block, atom_groups, settings):
    """Find every O with a donor bond lost and an acceptor bond gained."""
    initial, final = arc_atoms(is_block), arc_atoms(fs_block)
    if initial.get_chemical_symbols() != final.get_chemical_symbols():
        raise ValueError("O transfer endpoints must have identical atom order and elements")
    donor = atom_groups["is_atoms_A"]
    acceptor = atom_groups["is_atoms_B"]
    active = sorted(set(donor + acceptor))
    if (not active or set(donor) & set(acceptor) or
            any(type(i) is not int or i < 0 or i >= len(initial) for i in active)):
        raise ValueError("invalid O transfer adsorbate indices")
    initial_bonds = _bonds(initial, active, settings["o_transfer_bond_factor"])
    final_bonds = _bonds(final, active, settings["o_transfer_bond_factor"])
    lost, gained = initial_bonds - final_bonds, final_bonds - initial_bonds
    centers = []
    for x in donor:
        if initial[x].symbol != "O":
            continue
        for d in donor:
            if d == x or tuple(sorted((x, d))) not in lost:
                continue
            for a in acceptor:
                if tuple(sorted((x, a))) in gained:
                    centers.append({"x": x, "donor": d, "acceptor": a})
    if not centers:
        raise ValueError("endpoints contain no donor-O bond breaking and acceptor-O bond forming")
    transferred = {center["x"] for center in centers}
    if len(transferred) != 1:
        raise ValueError("O transfer endpoints must move exactly one O between fragments")
    x = next(iter(transferred))
    return {**atom_groups, "version": O_VALIDATION_VERSION, "X": "O", "index_base": 0,
            "symbols": initial.get_chemical_symbols(), "active_atoms": active,
            "centers": centers, "fs_atoms_A": [i for i in donor if i != x],
            "fs_atoms_B": sorted(acceptor + [x])}

def _hydrogen_bond_projection(atoms, vectors, hydrogen, partners, radii):
    best = 0.0
    for partner in partners:
        bond = atoms.get_distance(partner, hydrogen, mic=True, vector=True)
        length = np.linalg.norm(bond)
        cutoff = _H_TRANSFER_TS_BOND_FACTOR * (radii[hydrogen] + radii[partner])
        if 0.01 < length <= cutoff + 1e-12:
            relative = vectors[hydrogen] - vectors[partner]
            projection = abs(np.dot(relative, bond / length)) / max(np.linalg.norm(relative), 1e-10)
            best = max(best, projection)
    return best

def classify_hydrogen_mode(atoms, vectors, frequency, donor_indices, acceptor_indices):
    """Require the same H to have two local bonds with projected motion."""
    if vectors.shape != (len(atoms), 3):
        return "no_imag"
    radii = covalent_radii[atoms.numbers]
    donor = [i for i in donor_indices if 0 <= i < len(atoms) and atoms[i].symbol != "H"]
    acceptor = [i for i in acceptor_indices if 0 <= i < len(atoms) and atoms[i].symbol != "H"]
    hydrogen = [i for i in donor_indices if 0 <= i < len(atoms) and atoms[i].symbol == "H"]
    best = 0.0
    for h in hydrogen:
        donor_projection = _hydrogen_bond_projection(atoms, vectors, h, donor, radii)
        acceptor_projection = _hydrogen_bond_projection(atoms, vectors, h, acceptor, radii)
        best = max(best, min(donor_projection, acceptor_projection))
    if best >= 0.50 and frequency < -400:
        return "good"
    if best >= 0.30 and frequency < -100:
        return "medium"
    return "no_imag"

def classify_oxygen_mode(atoms, modes, metadata, settings):
    """Require a local donor-O-acceptor center and opposite bond stretches."""
    if atoms.get_chemical_symbols() != metadata["symbols"]:
        raise ValueError("O transfer TS atom order differs from its endpoints")
    if any(v.shape != (len(atoms), 3) for v, _ in modes):
        raise ValueError("O transfer mode vectors must match all ARC atoms")
    imaginary = [(v, f) for v, f in modes if f < -settings["o_transfer_imag_noise"]]
    frequency = min(f for _, f in modes)
    evidence = {"version": O_VALIDATION_VERSION, "settings": settings,
                "significant_imaginary_modes": len(imaginary), "frequency_cm1": frequency,
                "quality": "no_imag", "centers": []}
    if len(imaginary) != 1 or frequency >= settings["o_transfer_freq_min"]:
        evidence["reason"] = ("not_one_significant_imaginary_mode" if len(imaginary) != 1
                              else "frequency_above_threshold")
        return "no_imag", frequency, evidence
    vectors, frequency = imaginary[0]
    direction, details = classify_oxygen_direction(atoms, vectors, metadata, settings)
    quality = direction if direction != "rejected" else "no_imag"
    evidence.update(details, quality=quality)
    return quality, frequency, evidence

def classify_oxygen_direction(atoms, vectors, metadata, settings):
    """Screen an O-transfer Cartesian direction without assuming a frequency.

    Shared by LASP frequency validation and VTST dimer screening. Indices refer
    to the supplied atom order and are zero based. This cannot count imaginary
    frequencies or establish first-order-saddle connectivity.
    """
    vectors = np.asarray(vectors, dtype=float)
    if atoms.get_chemical_symbols() != metadata["symbols"]:
        raise ValueError("O transfer TS atom order differs from its endpoints")
    if vectors.shape != (len(atoms), 3) or not np.isfinite(vectors).all():
        raise ValueError("O transfer direction must contain finite vectors for all atoms")
    active = metadata["active_atoms"]
    if not active or len(set(active)) != len(active) or any(
            isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < len(atoms)
            for i in active):
        raise ValueError("invalid O transfer active atom indices")
    if not metadata["centers"]:
        raise ValueError("no O transfer reaction centers")
    from ..transfer_groups import GROUPS
    for center in metadata["centers"]:
        indices = [center[k] for k in ("x", "donor", "acceptor")]
        if len(set(indices)) != 3 or any(i not in active for i in indices):
            raise ValueError("O transfer center must contain three distinct active atoms")
        if atoms[center["x"]].symbol != GROUPS[metadata.get("X","O")][0]:
            raise ValueError("Transfer center does not match the attachment atom")
    evidence = {"quality": "rejected", "centers": []}
    moved = metadata.get("transferred_atoms", [])
    if len(moved) > 1:
        root = metadata["centers"][0]["x"]
        internal = {tuple(sorted((root,i))) for i in moved if i != root}
        if _bonds(atoms, moved, settings["o_transfer_bond_factor"]) != internal:
            evidence["reason"] = "fragment_connectivity_changed"
            return "rejected", evidence
    norm = np.linalg.norm(vectors[metadata["active_atoms"]])
    if norm <= 1e-12:
        evidence["reason"] = "zero_active_mode"
        return "rejected", evidence
    best = 0.
    radii = covalent_radii[atoms.numbers]
    for center in metadata["centers"]:
        x, d, a = (center[k] for k in ("x", "donor", "acceptor"))
        projections, stretches, lengths, cutoffs = [], [], [], []
        for partner in (d, a):
            bond = atoms.get_distance(partner, x, mic=True, vector=True)
            length = np.linalg.norm(bond)
            lengths.append(float(length))
            cutoffs.append(float(settings["o_transfer_ts_bond_factor"] * (radii[x] + radii[partner])))
            rel = vectors[x] - vectors[partner]
            stretch = float(np.dot(rel, bond / max(length, 1e-12)))
            projections.append(abs(stretch) / max(np.linalg.norm(rel), 1e-12))
            stretches.append(stretch / norm)
        score = min(projections)
        opposite = stretches[0] * stretches[1] < 0
        amplitude = min(map(abs, stretches))
        localized = all(.1 < length <= cutoff + 1e-12 for length, cutoff in zip(lengths, cutoffs))
        evidence["centers"].append({**center, "projections": projections,
                                    "normalized_stretches": stretches,
                                    "bond_lengths_A": lengths, "bond_cutoffs_A": cutoffs,
                                    "localized": localized})
        if localized and opposite and amplitude >= settings["o_transfer_min_stretch"]:
            best = max(best, score)
    quality = "good" if best >= .5 else "medium" if best >= .3 else "rejected"
    evidence.update(quality=quality, best_projection=best)
    if quality == "rejected":
        evidence["reason"] = ("reaction_bonds_too_long" if not any(c["localized"] for c in evidence["centers"])
                              else "wrong_transfer_mode")
    return quality, evidence
