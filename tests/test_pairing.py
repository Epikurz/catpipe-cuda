"""Equivalence of bounded collision checks to exhaustive interpolation."""
import numpy as np
import pytest
from ase import Atoms

from catpipe_engine.geometry import overlaps
from catpipe_engine.pairing import _PathCheck, _mic


@pytest.mark.parametrize("skew", [0., 3.8, 8.3])
def test_interpolation_matches_full_slab(skew):
    cell = [[9., 0., 0.], [skew, 6., 0.], [0., 0., 24.]]
    rng = np.random.default_rng(451)
    for count in range(1, 9):
        a = Atoms("Fe4COH", cell=cell, pbc=[True, True, False],
                  scaled_positions=rng.uniform(-.5, 1.5, (7, 3)))
        check = _PathCheck(a, .7)
        for scale in [.02, 2.5, 9.]:
            delta, lengths = _mic(rng.normal(size=(7, 3)) * scale, a.cell)
            frames = []
            for t in np.linspace(0, 1, max(2, count) + 1):
                image = a.copy()
                image.positions += t * delta
                frames.append(image)
            assert check.overlaps(a.positions, delta, lengths, count) == overlaps(
                frames, .7, device="cpu").any()


def test_midpoint_collision_across_periodic_edge():
    a = Atoms("HH", positions=[[.5, 0., 0.], [7.5, 0., 0.]], cell=[8., 8., 12.])
    delta = np.array([[-1., 0., 0.], [1., 0., 0.]])
    assert _PathCheck(a, .7).overlaps(a.positions, delta, np.ones(2), 2)


def test_invalid_nearest_member_falls_back_and_breaks_ties_by_energy():
    import networkx as nx
    from ase.calculators.singlepoint import SinglePointCalculator
    from catpipe_engine.pairing import _search

    def endpoint(idx, x, energy):
        a = Atoms("H", positions=[[x, 0, 0]], cell=[12] * 3, pbc=True)
        a.calc = SinglePointCalculator(a, energy=energy, forces=np.zeros((1, 3)))
        bonds = nx.Graph()
        bonds.add_node(0, symbol="H")
        return idx, a, ([0], []), bonds

    checked = []
    def valid(i, j, u, v):
        checked.append(v)
        return v != 1

    starts = {0: [endpoint(0, 0, 0)]}
    ends = {1: [endpoint(4, 3, -3), endpoint(2, 2, -1),
                endpoint(1, 1, 0), endpoint(3, 10, -2)]}
    pairs = _search(starts, ends, lambda *args: [(np.array([0]), {})],
                    .7, None, {0: 0}, {1: -3}, lambda *args: [], valid)
    assert checked == [1, 2, 3]
    assert len(pairs) == 1 and pairs[0].fs_member == 3
    assert pairs[0].total_move == pytest.approx(2.)


@pytest.mark.parametrize("skew", [0., 3.7])
def test_batched_filter_keeps_every_viable_path(skew):
    from catpipe_engine.pairing import _collision_filter
    rng = np.random.default_rng(3048)
    cell = [[8., 0., 0.], [skew, 8., 0.], [0., 0., 16.]]
    a = Atoms("FeCO", positions=[[1., 1., 1.], [3., 1., 1.], [5., 1., 1.]],
              cell=cell, pbc=True)
    check = _PathCheck(a, .7)
    candidates = []
    viable = set()
    for j in range(150):
        b = a.copy()
        b.positions[1:] += rng.uniform(-2.5, 2.5, (2, 3))
        if j % 5 == 0:
            b.positions[1] = [-1., 1., 1.]
        perm = np.array([0, 2, 1]) if j % 3 == 1 else np.arange(3)
        active = [2, 1] if j % 2 else [1, 2]
        candidates.append((j, (0, j, a, b, active, perm, {})))
        dx, d = _mic(b.positions[perm] - a.positions, a.cell)
        if not check.overlaps(a.positions, dx, d, int(d[active].max()//.5)):
            viable.add(j)
    kept = [k for k, _ in _collision_filter(iter(candidates), .7)]
    assert kept == sorted(kept)
    assert viable and viable.issubset(kept)
    assert len(kept) == 150 if skew else len(kept) < 150


@pytest.mark.parametrize("skew", [0., 2.])
def test_bond_graph_matches_ase_at_boundary_and_periodic_edge(skew):
    from ase.data import covalent_radii
    from catpipe_engine._chem.transfer_validation import _bonds
    from catpipe_engine.dissociation import _bond_graph
    atoms = Atoms("CHOH", cell=[[8.,0.,0.],[skew,8.,0.],[0.,0.,16.]], pbc=True,
                  positions=[[0,0,0],[.1,0,0],[7,0,0],[0,0,1]])
    atoms.positions[3, 2] = 1.15 * sum(covalent_radii[atoms.numbers[[0,3]]])
    ids = [3, 2, 0, 1]
    assert {tuple(sorted(edge)) for edge in _bond_graph(atoms, ids).edges} == _bonds(atoms, ids, 1.15)


def test_tied_candidates_across_topologies_stay_in_input_order():
    import networkx as nx
    from ase.calculators.singlepoint import SinglePointCalculator
    from catpipe_engine.pairing import _search

    def endpoint(i, y, ids):
        a = Atoms("HH", positions=[[0., y, 0.], [3., y, 0.]], cell=[10]*3, pbc=True)
        a.calc = SinglePointCalculator(a, energy=0., forces=np.zeros((2, 3)))
        graph = nx.Graph()
        graph.add_nodes_from(ids, symbol="H")
        return i, a, (ids, []), graph

    starts = {0: [endpoint(2, 0., [0, 1]), endpoint(0, 0., [1, 0]), endpoint(1, 0., [0, 1])]}
    ends = {1: [endpoint(4, 1., [0, 1]), endpoint(3, 1., [1, 0])]}
    checked = []

    def valid(i, j, u, v):
        checked.append((u, v))
        return True

    pairs = _search(starts, ends, lambda *args: [(np.arange(2), {})],
                    .7, None, {0: 0}, {1: 0}, lambda *args: [], valid)
    assert checked == [(i, j) for i in [2, 0, 1] for j in [4, 3]]
    assert (pairs[0].is_member, pairs[0].fs_member) == (0, 3)


@pytest.mark.parametrize("skew", [2.245252101, -8.3, 17.9])
def test_cached_mic_matches_ase_images_and_ties(skew):
    from ase.geometry import find_mic
    from ase.cell import Cell
    cell = Cell([[6.2236645, 0., 0.], [skew, 6.338072904, 0.], [0., 0., 26.]])
    offsets = np.random.default_rng(101).uniform(-4, 4, (400, 3))
    vectors = np.vstack([offsets, np.eye(3)*.5, -np.eye(3)*.5, np.zeros(3)]) @ cell
    expected = find_mic(vectors, cell, (True, True, False))
    actual = _mic(vectors, cell)
    for x, y in zip(actual, expected):
        np.testing.assert_allclose(x, y, rtol=0, atol=1e-13)


def test_symmetric_permutations_rank_like_exhaustive_distances():
    from itertools import permutations
    from ase.geometry import find_mic
    from catpipe_engine.pairing import _ranked
    rng = np.random.default_rng(996)
    cell = [[6.2, 0., 0.], [2.2, 6.3, 0.], [0., 0., 22.]]
    active = [3, 0, 2]
    def rows(n):
        for k in range(n):
            a = Atoms("HFeHH", cell=cell, positions=rng.random((4, 3))*3)
            yield k, (k, a, None, None, active, frozenset(active), ())
    left, right = list(rows(3)), list(rows(5))
    mappings = [(np.array([i, 1, j, k]), {}) for i,j,k in permutations(active)]
    ref = []
    for i, a in left:
        for j, b in right:
            for perm, _ in mappings:
                dx = (b[1].positions[perm] - a[1].positions)[active]
                _, d = find_mic(dx, cell, (True, True, False))
                if .5 <= d.max() <= 4.5 and d.sum() <= 13:
                    ref.append((d.sum(), i, j, tuple(perm)))
    got = [(move, row[0], row[1], tuple(row[5])) for move, row in
           _ranked({0:left}, {0:right}, {}, lambda *args: mappings)]
    assert got == sorted(ref, key=lambda item: item[0])
