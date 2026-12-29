import os
import numpy as np
import pytest
import torch
from ase import Atoms

from catpipe_engine.bias import coordinates, exchange, hills, walls
from catpipe_engine.enhanced import _inputs
from catpipe_engine.free_energy import wham, metad_surface
from catpipe_engine.slow_growth import KB


def test_coordination_force_and_periodic_images():
    x = torch.tensor([[[.2,.1,2.],[7.9,.2,.1],[2.,.1,.4],[3.5,1.,1.]]],
                     dtype=torch.double,requires_grad=True)
    cell = 8*torch.eye(3,dtype=torch.double)
    grad = torch.zeros_like(x)
    grad[0,:,2] = torch.tensor([1.,-.5,-.5,0.])
    cv, dcn, near = coordinates(x, grad, 0, torch.arange(1,4), cell,
                                cell.inverse(), torch.ones(3), 1.8,3.)
    assert near.item()==pytest.approx(np.linalg.norm([.3,-.1,1.9]))
    assert torch.allclose(dcn.sum(1),torch.zeros_like(x[:,0]))
    torch.testing.assert_close(torch.autograd.grad(cv.sum(),x)[0],dcn+grad)


def test_hill_and_wall_gradients():
    cv = torch.tensor([[1.2,.6],[2.,1.2]],dtype=torch.double,requires_grad=True)
    hist = cv.new_tensor([[1.,.5,.04],[2.1,1.5,.02],[0.,0.,0.]])
    bias, force = hills(cv,hist,cv.new_tensor([.2,.3]))
    u,f = walls(cv[:,0],1.4,1.8,20.)
    force[:,0] += f
    torch.testing.assert_close(-torch.autograd.grad((bias+u).sum(),cv)[0],force)


@pytest.mark.parametrize("phase",[0,1])
def test_exchange_metropolis(phase):
    z = torch.tensor([0.,1.,2.,3.,4.])
    order = torch.tensor([1,0,2,4,3])
    nxt,tried,accepted = exchange(order,z,z,2.,1.,phase,torch.full((4,),.3),True)
    assert tried.sum()==2 and accepted.sum()==1
    assert sorted(nxt.tolist())==list(range(5))
    assert nxt.tolist()==([0,1,2,4,3] if phase==0 else [1,0,2,3,4])
    for i in range(4):
        d = z[order[i]]-z[order[i+1]]
        assert bool(accepted[i])==(i%2==phase and np.log(.3)<2*float(d))


def test_wham_harmonic():
    rng = np.random.default_rng(13)
    centers = np.linspace(-.7,.7,15)
    spring = 5.
    k = .35
    data = rng.normal((spring*centers/(k+spring))[:,None],
                      np.sqrt(KB*300/(k+spring)),(15,20000))
    result = wham(data,centers,spring,300,bins=220)
    assert result["solved"] and result["overlap"].min()>.4
    mask = np.abs(result["grid"])<.56
    assert np.max(abs(result["pmf"][mask]-.5*k*result["grid"][mask]**2)) < .006


def test_disconnected_wham_is_not_a_profile():
    data = np.array([[.1,.2,.3],[2.,2.1,2.2]])
    result = wham(data,[.1,2.],4.,300)
    assert not result["solved"] and np.isnan(result["pmf"]).all()


def test_metad_grid_ignores_unsampled_regions():
    out = metad_surface([[.25,.25,.1]], [.15,.15], 10., [0,1],
                        [[.25,.25],[.75,.75]], shape=(2,2))
    assert out["estimate"][0,0]==0 and np.isnan(out["estimate"][0,1])
    assert out["estimate"][1,1] == pytest.approx(.1*10/9*(1-np.exp(-.25/.15**2)))


def test_input_translation_and_fixed_mask():
    atoms = Atoms('FeCO',positions=[[0,0,2],[1,0,4],[1,0,5]],cell=[8,8,15],pbc=True)
    args = atoms,[1,2],1,[0],[0],np.array([True,False,False])
    centers = np.array([2.,3.,4.])
    x, _, grad, _, inv, _ = _inputs(*args,None,centers,3,(2.,4.),3.)
    assert np.allclose((x*grad).sum((1,2)),centers)
    assert np.allclose(x[:,2,2]-x[:,1,2],1.)
    assert inv[0]==0 and (x[:,0]==atoms.positions[0]).all()
    with pytest.raises(ValueError):
        _inputs(*args,None,centers,3,(2.,4.),4.1)


@pytest.mark.skipif(not os.environ.get('CC_GROWTH_MODEL'), reason='needs model and CUDA')
def test_native_graph_and_output(tmp_path):
    from ase.io import read
    from catpipe_engine import Engine
    from catpipe_engine.enhanced_cli import save_result
    atoms = read(os.environ['CC_GROWTH_STRUCTURE'])
    e = Engine(os.environ['CC_GROWTH_MODEL'],d3=True)
    kw = dict(group=[56,57],anchor=56,metals=list(range(40)),reference=list(range(32,40)),
              steps=60,equil=10,stride=7,fix_mode='percent',fix_below=.3)
    for opts in (dict(method='umbrella', centers=[.65,.68,.71,.74],swap=5),
                 dict(method='metad', bounds=[.25,5.],walkers=4,pace=10)):
        r=e.enhanced_sample(atoms,**kw,**opts)
        rec=r['records']
        assert np.all(r['frames'][:,:,r['fixed']]==atoms.positions[r['fixed']])
        assert np.all(np.sort(rec[:,:,6])==np.arange(4))
        for j,t in enumerate(r['frame_steps']):
            x=r['frames'][j,rec[t,:,6].astype(int)]
            np.testing.assert_allclose(x[:,56,2]-x[:,32:40,2].mean(axis=1),rec[t,:,0],atol=1e-8)
        if 'exchange' in r:
            assert r['exchange'][0].tolist()==[7,7,7]
            assert r['exchange'][1].sum()>0
            np.testing.assert_allclose(rec[:,:,5],4*(rec[:,:,0]-r['centers'])**2)
        else:
            assert r['hills'].shape==(6,4,3)
            np.testing.assert_allclose(r['hills'][:,:,:2],rec[20::10,:,:2])
            np.testing.assert_allclose(r['hills'][:,:,2],.025*np.exp(-rec[20::10,:,5]/(9*KB*300)))
        save_result(r,tmp_path/opts['method'],atoms,opts,bins=10)


def test_combined_windows_with_different_stiffness():
    rng = np.random.default_rng(41)
    centers = np.array([-.2,-.1,0.,0.,.1,.2])
    k = np.array([4.,5.,3.,6.,7.,4.])
    samples = rng.normal(centers[:,None],np.sqrt(KB*300/k[:,None]),(6,20000))
    r = wham(samples,centers,k,300,bins=80)
    assert r["solved"]
    assert np.ptp(r["pmf"][np.abs(r["grid"])<.2])<.005
