from collections import Counter
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
from ase import Atoms
from ase.build import bcc100
from ase.cluster import Icosahedron
from ase.io import read

from catpipe_engine.cluster_sites import prepare, enumerate_sites, select_sites
from catpipe_engine.cluster_reactions import molecule, ParticleRules, state
from catpipe_app.__main__ import main


@pytest.mark.parametrize("shell,counts", [(2,[12,30,20]),(3,[42,120,80])])
def test_finite_particle(shell,counts):
    particle = Icosahedron("Fe",shell,latticeconstant=3.6)
    particle.rotate(37,[1,2,3])
    particle.translate([8,9,-1])
    a,ids,locked = prepare(particle[::-1])
    assert not locked and not a.pbc.any()
    sites = enumerate_sites(a,ids)
    assert Counter(s.kind for s in sites)==dict(zip(("top","bridge","hollow"),counts))
    assert all(s.normal@(s.center-a.positions.mean(0))>0 for s in sites)
    assert len(list(select_sites(sites,2)))==6


def test_crossing_support():
    slab = bcc100("Fe",(5,5,3),a=2.86,vacuum=12)
    part = Icosahedron("Fe",2,latticeconstant=3.6)
    part.translate([.4,1.5,slab.positions[:,2].max()+2.2-part.positions[:,2].min()])
    slab += part
    slab.wrap()
    a,ids,locked = prepare(slab,range(75,88))
    assert a.pbc.tolist()==[True,True,False]
    assert locked==list(range(25))
    assert np.allclose(a[ids].get_all_distances(),part.get_all_distances())
    sites = enumerate_sites(a,ids)
    assert any(s.region=="interface" and s.anchors[1]<75 for s in sites)
    assert all(s.normal[2]>=-.45 for s in sites)
    assert all(a.arrays["role"][i]=="support" for i in locked)


def test_winding_disconnected():
    slab = Atoms("Fe2",positions=[[0,0,0],[0,0,2]],cell=[2.5,10,16])
    with pytest.raises(ValueError,match="winds"):
        prepare(slab,[1])
    with pytest.raises(ValueError,match="Disconnected"):
        prepare(Atoms("Fe2",positions=[[0,0,0],[0,0,9]]))


def test_chemical_endpoints():
    mol,graph = molecule("CH")
    a,ids,_ = prepare(Atoms("Fe"))
    a += mol
    a.positions[1:] += a.positions[0]+[0,0,1.9]
    b = a.copy()
    b.positions[2] = b.positions[0]+[1.6,0,0]
    assert state(a,1,graph)=="intact"
    assert state(b,1,graph)=="products"
    def end(x,sign):
        return NS(structure=x,sign=sign,relaxation=NS(energy=-1.,converged=True))
    c = NS(plus=end(b,1),minus=end(a,-1),connected=False)
    rules = ParticleRules(1,graph,ids)
    result = rules.verify(c,rules,0.)
    assert result["verified"] and result["initial_sign"]==-1
    assert result["energies"]["barrier_eV"]==1.
    assert result["initial_region"]==result["final_region"]=="cluster"
    b.positions[2] += [0,0,6]
    assert not rules.verify(c,rules,0.)["verified"]


def test_prepare_cli(tmp_path):
    path = tmp_path/"fe.xyz"
    Icosahedron("Fe",2,latticeconstant=3.6).write(path)
    out = tmp_path/"preview"
    args = ["cluster","--structure",str(path),"--kind","cluster","--prepare-only",
            "--output",str(out),"--max-per-type","1","--rotations","2"]
    assert main(args)==0
    report = json.loads((out/"summary.json").read_text())
    assert report["seeds"]==6
    assert report["ads_indices"]==[13,14]
    seed = read(out/"seeds.extxyz")
    assert seed.arrays["role"][-1]=="adsorbate"
    assert not seed.pbc.any()
    with pytest.raises(FileExistsError):
        main(args)
