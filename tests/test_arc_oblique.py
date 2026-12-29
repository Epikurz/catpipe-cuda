"""ARC must reproduce the full metric, including tilted vacuum vectors."""
import json

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import read

from catpipe_engine._chem import ADS
from catpipe_engine._chem.lasptools import carblocklist2strulist
from catpipe_engine.lasp_output import _block
from catpipe_engine.dissociation import _generate


@pytest.mark.parametrize("cell", [
    [[9,0,0],[-4.5,7,0],[0,5.5,31]],
    [[9,0,0],[3,7,0],[-2,4,24]],
    [[9,0,0],[0,7,0],[0,0,31]],
])
def test_arc_cell_metric(cell):
    a=Atoms('NH', positions=[[1,2,3],[1,2,4]],cell=cell,pbc=True)
    a.rotate(17,'y',rotate_cell=True)
    block,_=_block(a,None,0)
    parsed=carblocklist2strulist([block])[0][0]
    np.testing.assert_allclose(parsed.D2C,cell,rtol=0,atol=1e-8)
    np.testing.assert_allclose(np.array([row[:3] for row in parsed.all]),
                               a.get_scaled_positions(wrap=False),atol=1e-8)


def test_fs_preserves_fixed_slab_with_tilted_vacuum():
    from catpipe_app.project import DATA
    slab=read(DATA/'Fe_bcc_100_2x2.vasp')
    slab.cell[1,0]=-2.2
    slab.cell[2,:2]=[1.2,3.4]
    slab.set_constraint(FixAtoms(indices=[0,1,2]))
    z=slab.positions[:,2].max()+1.9
    a=slab+Atoms('NH',positions=[[2,2,z],[2,2,z+1.03]])
    frames,_=_generate(a,'NH',['H','N'],json.loads(ADS.read_text()),None,.7,'cpu')
    assert frames
    for frame in frames:
        np.testing.assert_allclose(frame.positions[:len(slab)],slab.positions,rtol=0,atol=1e-8)
