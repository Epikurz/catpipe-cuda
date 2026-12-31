"""Chemical verification of a dissociation saddle, independent of site matching."""
from collections import Counter
import json
from pathlib import Path

from .ts_rules import write_arc
from catpipe_tools.quality import grade


def verify_dissociation(c, rules, ts_energy):
    """Verify downhill species in either orientation. Bond mapping is diagnostic."""
    from ._chem.lasptools import ALLSTR, carblocklist2strulist
    from .lasp_output import _block
    from .dissociation import _bond_graph

    info = dict(verified=False,matched=False,connectivity=c.status)
    if c.plus is None or c.minus is None:
        return dict(info,reason=c.status)
    ends = (c.plus,c.minus)
    info["endpoints"] = [dict(sign=e.sign,energy_eV=e.relaxation.energy,
                              converged=bool(e.relaxation.converged),fmax=e.relaxation.fmax)
                         for e in ends]
    if c.status not in ("connected","mismatch","ambiguous","distinct","same_endpoint"):
        return dict(info,reason=c.status)
    if not all(e.relaxation.converged and e.relaxation.energy<ts_energy for e in ends):
        return dict(info,reason="invalid_downhill")
    archive = ALLSTR([])
    archive.blocked = [_block(e.structure,e.relaxation,i)[0] for i,e in enumerate(ends)]
    archive.allstr = carblocklist2strulist(archive.blocked)
    from .roles import grouped
    traced = "ads_indices" in rules.reaction or "is_atoms_A" in rules.reaction
    groups = [grouped(e.structure,rules.ids) for e in ends] if traced else None
    labels = archive.recog(rules.graph,overlap_factor=rules.factor,device="cpu",ads_by_frame=groups)
    for endpoint,names in zip(info["endpoints"],labels,strict=True):
        endpoint["labels"] = names
    if archive.geometry_rejections:
        return dict(info,reason="geometry")
    transfer = rules.reaction.get("type") == "transfer"
    def expected(names):
        if traced:
            return Counter(names)
        return Counter([s for s in names if s != "C"] or ["C"])
    if rules.reaction.get("type") == "diffuse":
        from .pairing import _mic
        import numpy as np
        if c.status == "same_endpoint":
            return dict(info, reason="same_endpoint")
        delta = ends[1].structure.positions[rules.ids] - ends[0].structure.positions[rules.ids]
        dx, _ = _mic(delta, ends[0].structure.cell)
        info["hop_A"] = float(np.linalg.norm(dx.mean(axis=0)[:2]))
        if info["hop_A"] < rules.reaction.get("min_hop_A", .5):
            return dict(info, reason="no_site_change")
        start = wanted = Counter([rules.name])
        if c.connected and c.initial is ends[1]:
            ends, labels = ends[::-1], labels[::-1]
    elif transfer:
        start = expected([rules.reaction["A_is"], rules.reaction["B_is"]])
        wanted = expected([rules.reaction["A_fs"], rules.reaction["B_fs"]])
    else:
        start, wanted = Counter([rules.name]), expected(rules.products)
    for i,j in ((0,1),(1,0)):
        if Counter(labels[i])!=start or Counter(labels[j])!=wanted:
            continue
        initial,final = ends[i],ends[j]
        a,b = (_bond_graph(x.structure,sorted(rules.ids)) for x in (initial,final))
        lost = set(a.edges)-set(b.edges)
        bond = sorted(next(iter(lost))) if len(lost)==1 else None
        expected = rules.reaction.get("broken_bond")
        if expected is not None:
            info["bond_matched"] = bond is not None and set(expected)==set(bond)
        ei,ef = initial.relaxation.energy,final.relaxation.energy
        return dict(info,verified=True,matched=c.connected and c.initial is initial,
                    initial_sign=initial.sign,broken_bond=bond,
                    energies=dict(initial_eV=ei,ts_eV=ts_energy,final_eV=ef,
                                  barrier_eV=ts_energy-ei,reverse_barrier_eV=ts_energy-ef,
                                  reaction_eV=ef-ei))
    return dict(info,reason="species")


def archive_hit(root,key,result,metadata):
    """Archive nested Good, Verified and Strict Verified results."""
    root = Path(root)
    v = result.report.get("verification",dict(verified=False,reason="not_run"))
    record = dict(metadata,key=key,ts_eV=result.dimer.energy,verification=v)
    if "strict_check" in result.report:
        record["strict_check"] = result.report["strict_check"]
    record.update(grade(record))
    good = root/"good"/key
    good.mkdir(parents=True)
    ts = (result.dimer.structure,result.dimer.energy)
    write_arc(good/"TSstr.arc",[ts])
    (good/"result.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    if v["verified"]:
        verified = root/"verified"/key
        verified.mkdir(parents=True)
        c = result.connectivity
        a,b = (c.plus,c.minus) if v["initial_sign"]==1 else (c.minus,c.plus)
        first,last = (a.structure,a.relaxation.energy),(b.structure,b.relaxation.energy)
        write_arc(verified/"uncm.arc",[first,last])
        write_arc(verified/"IS_TS_FS.arc",[first,ts,last])
        (verified/"result.json").write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
        if record["strict_verified"]:
            strict = root/"strict_verified"/key
            strict.mkdir(parents=True)
            for source in (good/"TSstr.arc", verified/"result.json", verified/"uncm.arc",
                           verified/"IS_TS_FS.arc"):
                (strict/source.name).write_bytes(source.read_bytes())
    return record


def write_indexes(root,records):
    verified = [r for r in records if r["verification"]["verified"]]
    strict = [r for r in verified if grade(r)["strict_verified"]]
    for name,items in (("good",records),("verified",verified),("strict_verified",strict)):
        path = Path(root)/name
        path.mkdir(exist_ok=True)
        (path/"index.json").write_text(json.dumps(items,indent=2,allow_nan=False)+"\n")
    return dict(good=len(records),verified=len(verified),strict_verified=len(strict),
                matched=sum(bool(v["verification"]["matched"]) for v in verified))
