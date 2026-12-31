"""Experimental finite and supported particle workflow."""
import argparse
import json
from pathlib import Path

import numpy as np
from ase.calculators.singlepoint import SinglePointCalculator
from ase.io import read, write

from .cluster_sites import mic, prepare, enumerate_sites, select_sites, unfold
from .cluster_reactions import (assess, contact_region, contacts, distinct, molecule, ParticleRules,
                                place, product_seeds, relax)


def indices(value):
    result = []
    for token in value.split(","):
        start, sep, stop = token.partition("-")
        lo, hi = int(start), int(stop) if sep else int(start)
        if not 0<=lo<=hi:
            raise argparse.ArgumentTypeError("Expected zero-based inclusive ranges")
        result.extend(range(lo,hi+1))
    return result


def run(o):
    fmt = {".arc":"dmol-arc",".vasp":"vasp"}.get(o.structure.suffix.lower())
    a = read(o.structure,format=fmt,index=0)
    cluster = o.cluster_indices
    if o.support_count is not None:
        if not 0<o.support_count<len(a):
            raise ValueError("Expected support count between 1 and N-1")
        cluster = range(o.support_count,len(a))
    base,ids,fixed = prepare(a,cluster,o.fixed,o.fix_fraction,o.vacuum)
    n = len(base)
    mol,target = molecule(o.species)
    if o.dissociate and (len(mol)!=2 or target.number_of_edges()!=1):
        raise ValueError("Dissociation currently requires a bonded diatomic")
    engine = None
    if not o.prepare_only:
        from .backends import create_engine
        engine = create_engine(o.model,backend=o.backend,batch_size=o.batch_size,d3=False)
    out = o.output
    out.mkdir(parents=True,exist_ok=False)
    report = dict(kind=o.kind,pbc=base.pbc.tolist(),cluster=ids,fixed=fixed,species=o.species,
                  ads_indices=list(range(n,n+len(mol))),d3=False,prepare_only=o.prepare_only)

    def save(stage):
        report["stage"] = stage
        tmp = out/"summary.tmp"
        tmp.write_text(json.dumps(report,indent=2,default=lambda v:v.tolist())+"\n")
        tmp.replace(out/"summary.json")
        print(stage,flush=True)

    if engine:
        base = next(relax(engine,[base],fixed,o))
        report.update(bare_eV=base.get_potential_energy(),bare_fmax=base.info["fmax"])
        if not base.info["converged"]:
            write(out/"bare.extxyz",base)
            save("bare_unconverged")
            return 1
        unfold(base,ids)
    write(out/"bare.extxyz",base)
    sites = [s for s in enumerate_sites(base,ids,o.alpha)
             if (o.region=="both" or s.region==o.region) and s.kind in o.site_types]
    report["sites"] = [vars(s) for s in sites]
    index = {id(s):k for k,s in enumerate(sites)}
    seeds = []
    report["rejected"] = []
    for s in select_sites(sites,o.max_per_type):
        for t in np.arange(o.rotations)*360/o.rotations:
            b = base.copy()
            b.info = dict(site=index[id(s)],angle=float(t),seed=len(seeds))
            b += mol
            b.arrays["role"][n:] = "adsorbate"
            b.positions[n:] = place(base,mol,s,t)
            if contacts(b,n).min()<.65:
                report["rejected"].append(dict(site=index[id(s)],angle=float(t),reason="overlap"))
                continue
            seeds.append(b)
    report["seeds"] = len(seeds)
    if not seeds:
        save("no_sites")
        return 1
    write(out/"seeds.extxyz",seeds)
    save("prepared")
    if not engine:
        return 0

    def optimize(name,frames,desired):
        rows = report[name] = []
        kept = []
        for a in relax(engine,frames,fixed,o):
            row = assess(a,ids,n,target)
            rows.append({**a.info,**row})
            write(out/(name+".extxyz"),a,append=True)
            if row["state"]==desired and (o.allow_support or row["region"]!="support"):
                kept.append(a)
        return kept

    initial = list(distinct(optimize("is",seeds,"intact"),n))
    report["unique_is"] = [a.info["seed"] for a in initial]
    if not initial:
        save("no_bound_is")
        return 1
    write(out/"unique_is.extxyz",initial)
    save("adsorption_complete")
    if not o.dissociate:
        return 0
    parents = {a.info["seed"]:a for a in initial}
    candidates = [b for a in initial for b in product_seeds(a,n,sites,o.neighbors)]
    for k,b in enumerate(candidates):
        b.info["candidate"] = k
    finals = optimize("fs",candidates,"products")
    # Give each parent one short path before exploring its longer alternatives.
    queues = []
    for k,a in parents.items():
        def cost(b):
            displacement = mic(a,b.positions-a.positions)
            return np.linalg.norm(displacement * np.sqrt(a.get_masses()[:,None]))
        group = distinct([b for b in finals if b.info["parent"]==k],n)
        queues.append([(a,b) for b in sorted(group,key=cost)])
    pairs = [q[i] for i in range(max(map(len,queues))) for q in queues if i<len(q)]
    report["pairs"] = [[a.info["seed"],b.info["candidate"]] for a,b in pairs]
    if not pairs:
        save("no_pairs")
        return 1
    write(out/"pairs.extxyz",[x for pair in pairs for x in pair])
    save("pairs_ready")
    if not o.max_pairs:
        return 0
    from .auto_ts import auto_ts
    spec = dict(type="dissociate",is_name=o.species,fs_name1=mol[0].symbol,
                fs_name2=mol[1].symbol,broken_bond=[n,n+1])
    report["searches"] = []
    for k,(a,b) in enumerate(pairs[:o.max_pairs]):
        result = auto_ts(engine,a,b,config=None,reaction=spec,fixed_indices=fixed,
                         particle_rules=ParticleRules(n,target,ids,o.allow_support),split_peaks=False,
                         full_check=o.full_check,mass_weighted_screen=False,
                         verify=True,neb_steps=o.neb_steps)
        report["searches"].append(dict(pair=k,good=result.good,verified=result.verified,
                                       strict_verified=result.strict_verified,status=result.status,detail=result.report))
        def snapshot(frame,energy):
            x = frame.copy()
            x.info = dict(pair=k)
            x.calc = SinglePointCalculator(x,energy=energy)
            return x
        if result.good:
            ts = snapshot(result.dimer.structure,result.dimer.energy)
            report["searches"][-1]["ts_region"] = contact_region(ts,n)
            ts.set_array("mode",(result.full if o.full_check else result.final).mode())
            write(out/f"ts_{k}.extxyz",ts)
            if result.verified:
                left,right = result.downhill_pair()
                write(out/f"verified_{k}.extxyz",[snapshot(*left),ts,snapshot(*right)])
        save("searched_pair_"+str(k))
    report["counts"] = {key:sum(bool(row[key]) for row in report["searches"])
                        for key in ("good","verified","strict_verified")}
    save("search_complete")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--structure",required=True,type=Path)
    p.add_argument("--kind",choices=["cluster","supported"],required=True)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--cluster-indices",type=indices,help="Zero-based, e.g. 12,15-20")
    g.add_argument("--support-count",type=int,help="First N atoms are support")
    p.add_argument("--fixed",type=indices,help="Replace automatic support selection, retain input constraints")
    p.add_argument("--fix-fraction",type=float,default=.3)
    p.add_argument("--vacuum",type=float,default=12.)
    p.add_argument("--alpha",type=float)
    p.add_argument("--region",choices=["both","cluster","interface"],default="both")
    p.add_argument("--allow-support",action="store_true",help="Keep endpoints migrated to bare support")
    p.add_argument("--site-types",nargs="+",choices=["top","bridge","hollow"],default=["top","bridge","hollow"])
    p.add_argument("--max-per-type",type=int,default=0,help="Per region, zero enumerates all")
    p.add_argument("--rotations",type=int,default=1)
    p.add_argument("--species",default="CO")
    p.add_argument("--output",required=True,type=Path)
    m = p.add_mutually_exclusive_group(required=True)
    m.add_argument("--prepare-only",action="store_true")
    m.add_argument("--model",type=Path)
    p.add_argument("--backend",choices=["auto","hpnn","hpnn2"],default="auto")
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--steps",type=int,default=400)
    p.add_argument("--fmax",type=float,default=.05)
    p.add_argument("--dissociate",action="store_true",help="Generate relaxed diatomic IS/FS pairs")
    p.add_argument("--neighbors",type=int,default=4,help="Destinations per moving atom")
    p.add_argument("--max-pairs",type=int,default=0,help="Auto-TS budget, zero stops at pairs")
    p.add_argument("--neb-steps",type=int,default=60)
    p.add_argument("--full-check",action="store_true")
    o = p.parse_args()
    if (o.kind=="supported") != (o.cluster_indices is not None or o.support_count is not None):
        p.error("Only supported particles require --cluster-indices or --support-count")
    if o.kind=="cluster" and o.region=="interface":
        p.error("Interface requires supported particle")
    if not o.fmax>0 or (o.alpha is not None and not o.alpha>0):
        p.error("Expected positive fmax and alpha")
    if min(o.rotations,o.batch_size,o.steps,o.neighbors,o.neb_steps)<1 or min(o.max_pairs,o.max_per_type)<0:
        p.error("Invalid sampling limits")
    if (o.max_pairs and not o.dissociate) or (o.dissociate and o.prepare_only):
        p.error("Search requires --dissociate and a model")
    if o.model and o.model.suffix.lower()!=".pth":
        p.error("Particle workflow currently supports HPNN .pth only")
    return run(o)


if __name__=="__main__":
    raise SystemExit(main())
