"""Search adsorption geometries while preserving the initial adsorbate bond graph."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .constraints import add_constraint_args, constraint_args
from .backends import HPNN_BACKENDS, create_engine
from .hopping import HoppingResult, Minimum


def _checkpoint(path, result, signature):
    meta = dict(signature=signature,history=result.history,bonds=result.bonds,
                native_seconds=result.native_seconds)
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f,meta=json.dumps(meta,allow_nan=False),fixed=result.fixed,
                 pairs=result.pairs,bounds=result.bounds,distances=result.distances,
                 positions=[m.positions for m in result.minima],
                 energy=[m.energy for m in result.minima],fmax=[m.fmax for m in result.minima])
    tmp.replace(path)


def _load(path, signature):
    with np.load(path,allow_pickle=False) as data:
        meta = json.loads(str(data['meta']))
        if meta['signature']!=signature:
            raise ValueError("Input, model or hopping settings changed since checkpoint")
        minima = [Minimum(x,float(e),float(f)) for x,e,f in
                  zip(data['positions'],data['energy'],data['fmax'],strict=True)]
        return HoppingResult(minima,meta['history'],list(map(tuple,meta['bonds'])),
                             data['pairs'],data['bounds'],data['distances'],data['fixed'],
                             meta['native_seconds'])


def _export(folder, atoms, result):
    from ase.io import write
    from ase.constraints import FixAtoms
    from .lasp_output import _block, HEADER
    frames = []
    for idx,m in sorted(enumerate(result.minima),key=lambda item:item[1].energy):
        frame = atoms.copy()
        frame.positions[:] = m.positions
        frame.set_constraint(FixAtoms(mask=result.fixed))
        frame.info = dict(energy=m.energy,fmax_eV_A=m.fmax,minimum_id=idx)
        frames.append(frame)
    write(folder/'minima.extxyz',frames,format='extxyz')
    write(folder/'best.extxyz',frames[0],format='extxyz')
    if np.all(atoms.pbc):
        blocks = [''.join(_block(atoms,result.minima[a.info['minimum_id']],i)[0])
                  for i,a in enumerate(frames,1)]
        (folder/'minima.arc').write_text(HEADER+''.join(blocks))
        (folder/'best.arc').write_text(HEADER+blocks[0])
    np.savetxt(folder/'pairs.csv',np.column_stack((result.pairs,np.isfinite(result.bounds[:,1]),
                result.bounds,result.distances)),fmt=['%d']*3+['%.12g']*4,delimiter=',',
                header='i,j,bonded,lower_A,upper_A,min_A,max_A',comments='')
    summary = dict(best_eV=result.best.energy,unique_minima=len(result.minima),
                   native_seconds=result.native_seconds,bonds=result.bonds,
                   fixed_indices=np.flatnonzero(result.fixed).tolist(),
                   collisions=sum(h['collisions'] for h in result.history),
                   backtracks=sum(h['backtracks'] for h in result.history))
    (folder/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(json.dumps(summary))


def main():
    from .surface import read_slab
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model','input','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--group',type=int,nargs='+',required=True,help='Zero-based adsorbate indices')
    parser.add_argument('--d3',action='store_true')
    parser.add_argument('--resume',action='store_true',help='Continue until the requested total hop count')
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument("--calculator-backend", choices=HPNN_BACKENDS, default="hpnn")
    for name,default in dict(hops=10,walkers=1,seed=42,md_steps=600,md_min_steps=80,
                             md_minima=2,opt_steps=500,temperature=1000.,max_temperature=5000.,
                             energy_window=.5,dt=.25,fmax=.03,tolerance=.25,
                             bond_min=.78,bond_max=1.15,hh_max=1.05).items():
        parser.add_argument('--'+name.replace('_','-'),type=type(default),default=default)
    parser.add_argument('--surface-temperature',type=float,help='Initial kick for mobile surface atoms in K')
    add_constraint_args(parser)
    args = parser.parse_args()
    folder = args.output
    calculator_backend = vars(args).pop("calculator_backend")
    opts = vars(args).copy()
    for k in ('model','input','output','device','d3','resume'):
        opts.pop(k)
    opts.update(constraint_args(args))
    if args.input.suffix.lower() in ('.xyz','.extxyz'):
        from ase.io import read
        atoms = read(args.input,index=0,format='extxyz')
        atoms.calc = None
    else:
        atoms = read_slab(args.input)
    settings = dict(opts,d3=args.d3,model_sha256=sha256(args.model.read_bytes()).hexdigest(),
                    input_sha256=sha256(args.input.read_bytes()).hexdigest())
    if calculator_backend == "hpnn2":
        settings["calculator_backend"] = calculator_backend
    signature = {k:v for k,v in settings.items() if k!='hops'}
    checkpoint = folder/'checkpoint.npz'
    restart = _load(checkpoint,signature) if args.resume else None
    if restart and restart.history[-1]['hop']>args.hops:
        parser.error('--hops must be at least the completed hop count')
    if not args.resume and folder.exists():
        parser.error('Choose a new output directory or --resume')

    engine = create_engine(args.model, backend=calculator_backend, device=args.device, d3=args.d3)
    folder.mkdir(parents=True,exist_ok=args.resume)
    log = folder/'history.jsonl'
    def progress(result):
        _checkpoint(checkpoint,result,signature)
        with log.open('a') as f:
            for row in result.history[-args.walkers:]:
                f.write(json.dumps(row)+'\n')
        print(f"hop {result.history[-1]['hop']}/{args.hops}  minima {len(result.minima)}  "
              f"best {result.best.energy:.6f} eV",flush=True)
    if restart:
        log.write_text(''.join(json.dumps(row)+'\n' for row in restart.history))
    (folder/'settings.json').write_text(json.dumps(settings,indent=2)+'\n')
    result = engine.minima_hopping(atoms,callback=progress,restart=restart,**opts)
    _export(folder,atoms,result)


if __name__=='__main__':
    main()
