"""Stable element grouping. Permutations are zero based and local to one frame."""
from dataclasses import dataclass

import numpy as np

from .constraints import _indices

ELEMENT_ORDER = ("Fe", "C", "O", "H", "B", "Ba", "Cu", "K")


@dataclass(frozen=True)
class AtomOrder:
    new_to_old: tuple[int, ...]
    old_to_new: tuple[int, ...]

    @classmethod
    def from_symbols(cls, symbols, element_order=ELEMENT_ORDER):
        from ase.data import atomic_numbers
        symbols = tuple(symbols)
        if isinstance(element_order, str):
            raise ValueError("Pass a sequence of element symbols")
        priority = tuple(element_order)
        if len(set(priority)) != len(priority) or any(
                not atomic_numbers.get(s) for s in priority + symbols):
            raise ValueError("Invalid or duplicate element in element order")
        rank = {s: i for i, s in enumerate(priority)}
        # Stable sorting keeps substrate atoms before newly appended adsorbates.
        def key(i):
            s = symbols[i]
            return rank.get(s, len(rank)), s
        order = tuple(sorted(range(len(symbols)), key=key))
        return cls(order, tuple(np.argsort(order).tolist()))

    def indices(self, ids, *, inverse=False):
        mapping = self.new_to_old if inverse else self.old_to_new
        return np.asarray(mapping, dtype=int)[_indices(ids, len(mapping), "atom indices")]

    def vectors(self, values, *, inverse=False):
        """Permute (..., N, 3) positions, forces or full Cartesian modes."""
        array = np.asarray(values)
        if array.shape[-2:] != (len(self.new_to_old), 3):
            raise ValueError("Expected full atom vectors (..., N, 3)")
        return np.take(array, self.old_to_new if inverse else self.new_to_old, axis=-2)


def order_atoms(frame, element_order=ELEMENT_ORDER):
    """Return the ordered input geometry and map. ASE slicing remaps FixAtoms."""
    from ase.data import chemical_symbols
    from .engine import Structure
    symbols = [chemical_symbols[z] for z in frame.numbers]
    order = AtomOrder.from_symbols(symbols, element_order)
    if isinstance(frame, Structure):
        return Structure(np.take(frame.numbers, order.new_to_old),
                         order.vectors(frame.positions), frame.cell, frame.pbc), order
    return frame[list(order.new_to_old)], order


def optimize_ordered(engine, frames, orders, options):
    """Map explicit constraints from each input's numbering without mixing frames."""
    groups = {}
    fixed = tuple(options.get("fixed_indices", ()))
    active = options.get("active_indices")
    if active is not None:
        active = tuple(active)
    for i, order in enumerate(orders):
        key = (tuple(order.indices(fixed)),
               None if active is None else tuple(order.indices(active)))
        groups.setdefault(key, []).append(i)
    results = [None] * len(frames)
    for (f, a), ids in groups.items():
        kwargs = dict(options, fixed_indices=f, active_indices=a)
        batch = engine.optimize([frames[i] for i in ids], **kwargs)
        for i, result in zip(ids, batch, strict=True):
            results[i] = result
    return results
