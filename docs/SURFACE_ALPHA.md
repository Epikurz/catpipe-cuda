# Periodic slab surface selection

## Rolling probe (default)

Initial adsorption, dissociation product generation and transfer use the rolling probe on their respective bare slabs. Carbon vacancy enumeration keeps the alpha plateau criterion so recessed lattice carbon remains eligible. The separate cluster workflow is unchanged. Site placement still uses the existing periodic triangulation. Atom selection alone does not certify that each proposed adsorbate fits.

The slab must have in-plane a and b vectors and a continuous slab along z with vacuum above. The code wraps x and y periodically, clips the domain at the midpoint of the slab height and floods free space from the top. Each atom excludes probe centers inside its ASE covalent radius plus the probe radius. Six-connected grid nodes use spacing at most 0.20 Å along each lattice direction. A squared-distance margin of one quarter of the grid step squared protects edges against intersection. Periodic component merging connects opposite sides, including skewed cells.

Each atom in the upper half is sampled at 1024 approximately uniform directions on the inflated sphere. A tangent must be clear of other atoms and have an unobstructed line to a reachable corner of its grid cell. The accessible fraction times the inflated sphere area gives probe-center area in Å². Default site seeds require at least 1 Å² for both 0.6 and 1.4 Å probes. These are geometric heuristics. They can omit sites reachable only by small adsorbates. Narrow channels and near-threshold areas can depend on resolution. If no atom passes, automatic alpha selection runs with a probe_empty_ prefix in the logged method.

For C, H, O and N anchors, the generator also tests a probe of the corresponding ASE covalent radius (0.76, 0.31, 0.66 and 0.71 Å respectively). The result is the union of the original seeds and atoms accessible to any requested anchor with at least 1 Å² of probe-center area at or above the lowest seed. This depth limit restricts small probes from adding buried layers. These are candidate sites. Each placement still needs geometry checks and relaxation.

Run with CATPIPE_SURFACE_METHOD=alpha for a comparison or CATPIPE_SURFACE_METHOD=probe for the default. Use separate output directories. Campaign signatures include the method revision and older checkpoints cannot resume with this change. The initial adsorption log reports zero-based indices in the current structure order. No surface selection changes atom identities or chemical recognition.

For independent checks with adjustable settings, use the following in the project Python environment.

```python
from ase.data import covalent_radii
from catpipe_engine.surface import read_slab
from catpipe_engine._chem.surface_probe import rolling_surface

slab = read_slab("surface.vasp")
selection = rolling_surface(slab.positions, slab.cell.array, covalent_radii[slab.numbers],
                            probes=(0.6, 1.4), step=0.20, samples=1024, min_area=1.)
print(selection.indices)
for radius, areas in zip(selection.probes, selection.areas):
    print(radius, areas)
```

## Alpha plateau comparison

1. Replicate the slab 3 × 3 in the surface plane. Compute a single 3D Delaunay triangulation. For each tetrahedron of circumradius R, retain it for α < 1/R. A triangular face is exposed when only one of its neighboring tetrahedra survives.
2. Scan 0.15–0.80 Å⁻¹ in increments of 0.01 Å⁻¹. At each step collect the sorted central-cell indices of exposed vertices above the slab midpoint.
3. Require at least three consecutive identical sets containing the highest atom. Choose the widest interval, preferring a midpoint near 0.45 Å⁻¹ for ties. Use the lower middle sample for even lengths. The interval is sampled, so stability between grid points is not guaranteed.
4. For flat or degenerate geometries, or if no interval qualifies, use the top 1.5 Å as seeds. The site generator can also expand sparse seed sets across both periodic directions before triangulating in the surface plane.

After calling geometry.getsurface("alpha"), geometry.surface_selection contains method, alpha, interval and zero-based indices in that geometry's ordering. Initial adsorption logs include these fields. Explicit numeric calls such as geometry.getsurface(0.45, indices=True) retain the fixed-alpha implementation for comparison.

Plateau stability measures sensitivity to α. Inspect selected atoms on unusual surfaces. Use a fresh output directory for comparisons to avoid reusing cached structures. The selected surface subset is for site geometry only. It does not determine which atoms belong to an adsorbate.

## Atom membership

On a marked structure, surface selection excludes the recorded adsorbates before constructing the probe grid or alpha shape. Returned IDs and probe areas use the original atom order. Excluded atoms have zero area. Single-layer carbon vacancy selection also excludes marked atoms. Raw coordinate arrays contain no role information. Supply only substrate coordinates to the low-level rolling_surface function.

Use catpipe_engine.roles.mark(atoms, ids) with zero-based ASE indices. For dissociation or diffusion the explicit reaction ads_indices and marked endpoints must agree. A plain POSCAR or ARC round trip loses the ASE array. Retain the indices separately. Membership changes invalidate earlier campaign checkpoints.
