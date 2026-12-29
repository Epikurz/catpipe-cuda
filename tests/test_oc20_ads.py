import json
from collections import Counter

from ase import Atoms
import pytest
from catpipe_app import adsorbates, sketch
from catpipe_engine._chem.vasptools import struct
from catpipe_engine._chem.transfer_validation import _bonds
from catpipe_engine.dissociation import _bond_graph
from catpipe_tools.library import BUILTIN
from catpipe_tools.reactions import check_library, _validated_species

NEW = """NH N NO NH2 NH2OH NHNH N2 CH2CHOH NH2NH2 CHOCHO HONO HNO COHCOH CN COCHO
         CH3CO NH3 COHCHO NNH ONNH COCOH H2 ONNH2 CH3COH OOH""".split()


def slab_for(atoms):
    slab = struct.__new__(struct)
    slab.D2C = atoms.cell.array
    slab.all = [[*p,s] for p,s in zip(atoms.get_scaled_positions(),atoms.get_chemical_symbols())]
    return slab


@pytest.mark.parametrize('d,expected',[(.74,True),(.8,True),(.80001,False),(.4,False)])
def test_hh_window(d,expected):
    a = Atoms('H2',positions=[[0,0,0],[10-d,0,0]],cell=[10]*3,pbc=True)
    slab = slab_for(a)
    assert bool(slab.searchbond(slab.all)[0]) == expected
    assert bool(adsorbates.candidates(a,Counter('HH'))) == expected
    assert bool(sketch.bonds(a)) == expected
    if d >= .74:
        assert bool(_bonds(a,[0,1],1.15)) == expected
        assert bool(_bond_graph(a,[0,1]).edges) == expected


def test_added_species_roundtrip():
    ads, graphs = [json.loads((BUILTIN/f).read_text()) for f in ('ads.json','ads_graph.json')]
    check_library(graphs)
    for name in NEW:
        _validated_species(name,graphs[name])
        coords = ads[name]
        assert coords[0][:3]==[0,0,0] and min(r[2] for r in coords)==0
        a = Atoms([r[3] for r in coords],positions=[r[:3] for r in coords],cell=[20]*3,pbc=True)
        comp = Counter(a.get_chemical_symbols())
        hit, = adsorbates.candidates(a,comp)
        assert adsorbates.matches(hit,comp,graphs)==[name]
        assert slab_for(a).recognition(graphs)==[name]
