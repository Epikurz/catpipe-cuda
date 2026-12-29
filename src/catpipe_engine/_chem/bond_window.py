"""Default molecular recognition window, in angstroms."""
import numpy as np

# ASE H radius is 0.31 A. The generic 1.15 factor excludes molecular H2.
HH_MAX = 0.80
HH_LIMIT = HH_MAX + 1e-12  # include the boundary after cell transformations


def neighbor_cutoffs(numbers, radii):
    return np.where(numbers == 1, HH_MAX / 2, 1.15 * radii) + 1e-10


def in_window(distance, radius_sum, hh):
    upper = HH_LIMIT if hh else 1.15 * radius_sum
    return .78 * radius_sum <= distance <= upper
