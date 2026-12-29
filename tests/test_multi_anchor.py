"""Checks for permutation-invariant C2 height and smooth contact bias."""
import os
import numpy as np
import pytest
import torch
from ase import Atoms
from catpipe_engine.bias import multi_coordinates, coordinates
from catpipe_engine.enhanced import _inputs


def test_multi_anchor_gradients_and_exchange():
    x = torch.tensor([[[.2,.1,2.],[1.6,.2,2.5],[7.9,.2,.1],[2.,.1,.4]]],
                     dtype=torch.double,requires_grad=True)
    cell = torch.eye(3,dtype=torch.double)*8
    axis = x.new_tensor([0.,0.,1.])
    h = x.new_tensor([.5,.5,-.5,-.5])[:,None]*axis
    args = torch.tensor([2,3]),cell,cell.inverse(),torch.ones(3),1.8,3.
    cv, grad, near, sites = multi_coordinates(x,h,torch.tensor([0,1]),*args,axis)
    rev = multi_coordinates(x,h,torch.tensor([1,0]),*args,axis)
    for v,w in zip((cv,grad,near,sites.flip(1)), rev):
        torch.testing.assert_close(v,w)
    torch.testing.assert_close(cv[:,0],sites[:,:,0].mean(1))
    torch.testing.assert_close(cv[:,1],sites[:,:,1].sum(1))
    torch.testing.assert_close(grad.sum(1),torch.zeros_like(x[:,0]))
    torch.testing.assert_close(torch.autograd.grad(cv.sum(),x)[0],grad+h)
    from catpipe_engine.bias import hills
    q,g,_,_,extra = multi_coordinates(x,h,torch.tensor([0,1]),*args,axis,True)
    rev = multi_coordinates(x,h,torch.tensor([1,0]),*args,axis,True)
    torch.testing.assert_close(q,rev[0])
    torch.testing.assert_close(extra,rev[-1])
    torch.testing.assert_close(q[:,2],(sites[:,0,1]-sites[:,1,1]).square())
    energy,f = hills(q,x.new_tensor([[2.,2.,.2,.025]]),x.new_tensor([.1,.15,.2]))
    force = f[:,0,None,None]*h+f[:,1,None,None]*g+f[:,2,None,None]*extra
    torch.testing.assert_close(force,-torch.autograd.grad(energy.sum(),x)[0])
    for j in [0,1]:
        (_,_,d)=coordinates(x,h,j,*args)
        torch.testing.assert_close(d,sites[:,j,2])


def test_multi_anchor_periodic_geometry():
    a=Atoms('FeCCH',positions=[[0,0,6],[0,0,9.8],[1,0,.2],[2,0,.2]],cell=[10]*3,pbc=True)
    args=([0],[0],np.array([True,False,False,False]),None,np.array([3.,4.]),2,(3.,4.),3.)
    for ids in ([1,2],[2,1]):
        xyz,offset,h,*_=_inputs(a,[1,2,3],ids,*args)
        np.testing.assert_allclose((xyz*h).sum((1,2)),[3.,4.])
        np.testing.assert_allclose(xyz[:,2,2]-xyz[:,1,2],.4)
        np.testing.assert_allclose((xyz-offset)[1],a.positions,atol=1.e-10)
    for bad in ([1,1],[1,0],[],[1,4]):
        with pytest.raises(ValueError):
            _inputs(a,[1,2,3],bad,*args)


@pytest.mark.skipif(not os.getenv('CC_C2_STRUCTURE'),reason='needs CUDA, model and ethylene')
def test_cuda_multi_anchor():
    from catpipe_engine import Engine
    from catpipe_engine.surface import read_slab
    a=read_slab(os.environ['CC_C2_STRUCTURE'])
    engine=Engine(os.environ['CC_GROWTH_MODEL'],d3=True)
    args=dict(anchor=[56,57],group=list(range(56,62)),metals=list(range(40)),
              reference=list(range(32,40)),fixed_indices=list(range(10)),
              steps=50,equil=10,stride=5,track_bonds=[[56,57],[56,58]])
    for opts in (dict(method='umbrella',centers=[2.07,2.09,2.11],swap=3),
                 dict(method='metad',bounds=(1.,5.),pace=10),
                 dict(method='metad',bounds=(1.,5.),pace=10,asymmetry=True,sigma=(.1,.15,.2))):
        r=engine.enhanced_sample(a,**args,**opts)
        rec=r['records']
        sites=r['contacts']
        np.testing.assert_allclose(sites[:,:,:,0].mean(2),rec[:,:,0])
        np.testing.assert_allclose(sites[:,:,:,1].sum(2),rec[:,:,1])
        np.testing.assert_allclose(sites[:,:,:,2].min(2),rec[:,:,2])
        if opts.get('asymmetry'):
            np.testing.assert_allclose(r['asymmetry'],(sites[:,:,0,1]-sites[:,:,1,1])**2)
            np.testing.assert_allclose(r['hills'][:,:,2],r['asymmetry'][20::10])
        for j,t in enumerate(r['frame_steps']):
            x=r['frames'][j,rec[t,:,6].astype(int)]
            np.testing.assert_allclose(x[:,56:58,2]-x[:,32:40,2].mean(1)[:,None],sites[t,:,:,0])
            np.testing.assert_allclose(np.linalg.norm(x[:,56:57]-x[:,57:59],axis=-1),
                                       r['bond_lengths'][t])


def test_monitors_omit_equilibration(tmp_path):
    from catpipe_engine.enhanced import save_monitors
    sites=np.zeros((4,1,2,3))
    sites[:2]=100.
    sites[2:,0,0]=[1.,2.,1.8]
    sites[2:,0,1]=[1.4,.5,2.4]
    bond=np.array([9.,8.,1.5,1.3]).reshape(4,1,1)
    save_monitors(dict(records=np.zeros((4,1,7)),equil=1,contacts=sites,anchors=[5,6],
                       bond_pairs=[[5,6]],bond_lengths=bond),tmp_path)
    row=np.genfromtxt(tmp_path/'monitors.csv',delimiter=',',names=True)
    assert row['mean_height_spread_A']==pytest.approx(.4)
    assert row['mean_CN_spread']==pytest.approx(1.5)
    assert row['max_5_6_A']==pytest.approx(1.5)


def test_visited_volume():
    from catpipe_engine.free_energy import metad_surface
    samples = np.array([[1.25,.25,.25],[1.75,.75,.75]])
    h = np.array([[1.25,.25,.25,.025]])
    r = metad_surface(h,[.5,.5,.5],10,[1,2],samples,shape=(2,2,2))
    assert r['counts'].sum()==2
    assert np.isnan(r['estimate']).sum()==6
    assert r['estimate'][0,0,0]==0
    assert r['bias'][1,1,1]==pytest.approx(.025*np.exp(-1.5))
