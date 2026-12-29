"""Whole-atom constraints shared by all fixed-cell workflows."""
import numpy as np


def _indices(indices, n, name):
    values = list(indices)
    if (any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer))
            or not 0 <= i < n for i in values) or len(set(values)) != len(values)):
        raise ValueError(f"Invalid or duplicate {name} (zero-based)")
    return np.asarray(values, dtype=int)


MODES = ("absolute", "relative", "percent")


def height_limit(fix_below, max_height_to_fix, fix_mode=None):
    if fix_mode is not None and fix_mode not in MODES:
        raise ValueError("fix_mode must be absolute, relative or percent")
    if max_height_to_fix is not None:
        if fix_below is not None and fix_below != max_height_to_fix:
            raise ValueError("Conflicting fix_below and max_height_to_fix")
        fix_below = max_height_to_fix
    if fix_below is not None and not np.isfinite(fix_below):
        raise ValueError("Expected a finite fix_below height in Angstrom")
    if fix_mode is None or fix_below is None:
        return fix_below
    # CatPipe utils.lasptools.compute_fixlist uses nonpositive values to disable.
    if fix_below <= 0 or (fix_mode == "percent" and fix_below >= 1):
        return None
    return (fix_mode, fix_below)


def _below(z, limit):
    if not isinstance(limit, tuple):
        return z < limit  # Preserve v0.8 behavior when fix_mode is omitted.
    mode, value = limit
    if mode == "percent":
        count = max(1, round(len(z)*value))
        return np.argsort(z, kind="stable")[:count]
    return (z-z.min() if mode == "relative" else z) <= value


def selection(a, fixed_indices=(), active_indices=None, fix_below=None, *,
              reference=None, allow_frozen=False):
    """Resolve once at startup. NEB uses the first image for all height tests."""
    n = len(a.numbers)
    fixed = np.zeros(n, dtype=bool)
    fixed[_indices(fixed_indices, n, "fixed indices")] = True
    for c in getattr(a, "constraints", ()):
        if type(c).__name__ != "FixAtoms":
            raise ValueError("Only FixAtoms is supported for whole-atom constraints")
        fixed[c.get_indices()] = True
    if fix_below is not None:
        origin = a if reference is None else reference
        fixed[_below(np.asarray(origin.positions)[:, 2], fix_below)] = True
    active = (np.flatnonzero(~fixed) if active_indices is None
              else _indices(active_indices, n, "active indices"))
    if fixed[active].any():
        raise ValueError("Active atoms overlap fixed atoms")
    if not len(active) and not allow_frozen:
        raise ValueError("No active degrees of freedom")
    fixed[:] = True
    fixed[active] = False
    return fixed, active


def add_constraint_args(parser):
    parser.add_argument("--fixed-indices", type=int, nargs="+", default=[],
                        help="zero-based atoms to freeze")
    parser.add_argument("--active-indices", type=int, nargs="+",
                        help="zero-based atoms allowed to move")
    parser.add_argument("--fix-mode", choices=MODES, help="CatPipe height convention")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fix-below", type=float, help="freeze atoms with initial z below this height (Å)")
    group.add_argument("--max-height-to-fix", type=float, dest="fix_below",
                       help="CatPipe alias for --fix-below")


def constraint_args(args):
    options = dict(fixed_indices=args.fixed_indices, active_indices=args.active_indices,
                   fix_below=args.fix_below)
    if args.fix_mode is not None:
        options["fix_mode"] = args.fix_mode
    return options
