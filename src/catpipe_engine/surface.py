"""Prepare the pristine slab and independent single-carbon vacancies."""
from pathlib import Path

import numpy as np

from .constraints import height_limit, selection
from .ordering import order_atoms
from .ts_rules import write_arc


def read_slab(source):
    from ase.io import read
    from ase.geometry import cellpar_to_cell

    path = Path(source)
    with path.open() as stream:
        header = stream.readline().strip()
        comment = stream.readline()
    if header.startswith("!BIOSYM") or path.suffix.lower() == ".arc":
        fmt = "dmol-arc"
    elif (header.isdigit() and "Lattice=" in comment) or path.suffix.lower() in (".xyz", ".extxyz"):
        fmt = "extxyz"
    else:
        fmt = "vasp"
    slab = read(path, format=fmt, index=0)
    if not len(slab) or slab.cell.volume <= 1e-9 or not slab.pbc[:2].all():
        raise ValueError("A slab requires a full cell and periodic x,y directions")
    # The subsequent POSCAR/ARC workflow uses a periodic vacuum cell.
    slab.pbc = True
    canonical = cellpar_to_cell(slab.cell.cellpar())
    if not np.allclose(slab.cell, canonical, atol=1e-10, rtol=0):
        slab.set_cell(canonical, scale_atoms=True)
    slab.calc = None
    return slab


def surface_carbons(slab, path):
    from ._chem.vasptools import struct
    from .roles import selected
    # POSCAR does not retain the ASE role array. Use the same ordered input
    # for vacancy selection, including the single-layer shortcut.
    ads = selected(slab) or []
    substrate = np.ones(len(slab), dtype=bool)
    substrate[ads] = False
    if not substrate.any():
        raise ValueError("Vacancy selection requires substrate atoms")
    if np.ptp(slab.positions[substrate, 2]) < 1e-8:
        return np.flatnonzero(substrate & (slab.numbers == 6)).tolist()
    geometry = struct(str(path))
    if ads:
        geometry.ads_indices = ads
    # Vacancy enumeration includes recessed lattice carbon, even where a large
    # adsorbate cannot bind. Keep the independent geometric surface criterion.
    return [i for i in geometry.getsurface("alpha", indices=True) if slab.numbers[i] == 6]


def prepare_surface(engine, source, root, options, vacancies):
    from ase.constraints import FixAtoms
    from ase.io import write

    slab = read_slab(source)
    height = height_limit(options["fix_below"], None, options["fix_mode"])
    mask, _ = selection(slab, options["fixed_indices"], options["active_indices"],
                        height, allow_frozen=True)
    slab.set_constraint(FixAtoms(mask=mask))
    slab, order = order_atoms(slab)
    fixed = slab.constraints[0].get_indices().tolist() if slab.constraints else []
    root.mkdir(parents=True)
    source_path = root/"input.vasp"
    write(source_path, slab, format="vasp", direct=True, ignore_constraints=True)
    sites = surface_carbons(slab, source_path) if vacancies and 6 in slab.numbers else []
    # ASE slicing remaps the same frozen atoms after each independent deletion.
    frames = [slab] + [slab[np.arange(len(slab)) != i] for i in sites]
    batch = getattr(engine, "rxn_batches", {}).get("surface_batch")
    results = engine.optimize(frames, steps=options["steps"], fmax=options["fmax"],
                              **({"batch_size": batch} if batch else {}))
    accepted, failed = [], []
    for k, (atoms, result) in enumerate(zip(frames, results, strict=True)):
        valid = (result.converged and np.isfinite(result.energy) and
                 np.isfinite(result.positions).all() and np.isfinite(result.fmax))
        if not k:
            if not valid:
                raise RuntimeError(f"Surface did not converge, fmax={result.fmax}")
            slab.positions[:] = result.positions
            write(root/"surface.vasp", slab, format="vasp", direct=True, ignore_constraints=True)
            continue
        site = sites[k-1]
        info = dict(removed_index=site, input_index=order.new_to_old[site],
                    steps=int(result.steps), fmax=float(result.fmax) if np.isfinite(result.fmax) else None)
        if not valid:
            failed.append(info)
            continue
        atoms.positions[:] = result.positions
        accepted.append((atoms, dict(info, energy=float(result.energy))))
    if len(accepted) > 1:
        accepted.sort(key=lambda item: item[1]["energy"])
    pristine = results[0]
    write_arc(root/"surface.arc", [(slab, pristine.energy)] +
              [(atoms, row["energy"]) for atoms, row in accepted])
    return dict(energy=float(pristine.energy), fmax=float(pristine.fmax), steps=int(pristine.steps),
                fixed_indices=fixed, new_to_input=list(order.new_to_old),
                vacancies=[dict(row, frame=i) for i, (_, row) in enumerate(accepted, 2)],
                failed_vacancies=failed)
