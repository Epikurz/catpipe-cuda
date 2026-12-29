"""Per-saddle outputs for a reaction campaign."""

import numpy as np

from .freq_cli import save_result
from .ts_rules import write_arc


def movie(vib, folder, frames, amplitude):
    from ase import Atoms
    from ase.io import write

    index = int(vib.imaginary_indices[0])
    axis = vib.mode(index)
    axis *= amplitude / np.linalg.norm(axis, axis=1).max()
    center = Atoms(numbers=vib.numbers, positions=vib.positions, cell=vib.cell, pbc=True)
    center.info.update(mode=index, frequency_cm1=float(vib.frequencies_cm1[index]))
    with (folder/"movie.xyz").open("w") as stream:
        for phase in np.arange(frames) * (2 * np.pi / frames):
            image = center.copy()
            image.positions += np.sin(phase) * axis
            write(stream, image, format="extxyz")


def export_saddle(root, key, result, settings):
    good = root/"good"/key
    d = result.dimer
    np.savetxt(good/"MODECAR", d.mode, fmt="%20.12E")
    band = result.neb
    peak = result.report["peak"]
    if result.dimer_seed is not None:
        structure, seed, energy = result.dimer_seed
    else:
        structure, energy = band.images[peak], band.energies[peak]
        seed = result.pre.mode() if result.report["direction"] == "frequency" else band.mode
    np.savetxt(good/"MODECAR.initial", seed, fmt="%20.12E")
    write_arc(good/"dimer_start.arc", [(structure, energy)])
    vib = result.full or result.final
    save_result(vib, good/"freq")
    movie(vib, good/"freq", settings["movie_frames"], settings["amplitude"])
    write_arc(good/"uncm.arc", [(result.neb.images[i],result.neb.energies[i]) for i in (0,-1)])
