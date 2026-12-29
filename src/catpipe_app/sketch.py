"""Sketch an adsorbate and verify its atom-resolved bonds after a CUDA relaxation."""
from collections import Counter
import json
from pathlib import Path
import re
import sys

from . import adsorbates, project


def frame(atoms):
    from ase.constraints import FixAtoms
    fixed = set()
    for constraint in atoms.constraints:
        if not isinstance(constraint, FixAtoms):
            raise ValueError("仅支持整原子固定约束")
        fixed.update(map(int, constraint.get_indices()))
    return dict(atoms=[[s, *p] for s, p in zip(atoms.get_chemical_symbols(), atoms.positions.tolist())],
                cell=atoms.cell.tolist(), pbc=atoms.pbc.tolist(), fixed=sorted(fixed))


def load(req):
    source = req.get("file")
    if not source:
        raise ValueError("请先选择结构文件")
    return frame(adsorbates.structure(source, int(req.get("frame", 1))))


def structure(data):
    import numpy as np
    from ase import Atoms
    from ase.constraints import FixAtoms
    rows = data["atoms"]
    if not 1 <= len(rows) <= 1024:
        raise ValueError("结构需包含 1–1024 个原子")
    a = Atoms([r[0] for r in rows], positions=[r[1:] for r in rows],
              cell=data["cell"], pbc=data["pbc"])
    if not np.isfinite(a.positions).all() or not np.isfinite(a.cell.array).all():
        raise ValueError("坐标或晶胞无效")
    fixed = data.get("fixed", [])
    if any(type(i) is not int or not 0 <= i < len(a) for i in fixed):
        raise ValueError("固定原子索引无效")
    if fixed:
        a.set_constraint(FixAtoms(indices=fixed))
    return a


def bonds(atoms):
    """Same radius window as ADS. Metal contacts are only visual guides."""
    from ase.data import covalent_radii
    from ase.neighborlist import neighbor_list
    from catpipe_engine._chem.bond_window import in_window, neighbor_cutoffs
    radii = covalent_radii[atoms.numbers]
    result = []
    i, j, dv, dist = neighbor_list("ijDd", atoms, neighbor_cutoffs(atoms.numbers, radii))
    for a, b, vector, d in zip(i.tolist(), j.tolist(), dv, dist):
        if a >= b or not in_window(d, radii[a]+radii[b], atoms.numbers[a] == atoms.numbers[b] == 1):
            continue
        count = sum(atoms[k].symbol in "CHON" for k in (a,b))
        if count:
            result.append(dict(i=a, j=b, vector=vector.tolist(), distance=float(d), ads=count==2))
    return result


def indices(atoms, selected):
    if not selected or any(type(i) is not int or not 0 <= i < len(atoms)
                           or atoms[i].symbol not in "CHON" for i in selected):
        raise ValueError("请选中 C、H、O、N 中的目标原子")
    return set(selected)


def connected(atoms, selected, edges):
    group = indices(atoms, selected)
    while True:
        before = len(group)
        for edge in edges:
            if edge["ads"] and (edge["i"] in group or edge["j"] in group):
                group.update([edge["i"], edge["j"]])
        if before == len(group):
            return sorted(group)


def inspect(req):
    a = structure(req["frame"])
    edges = bonds(a)
    group = connected(a, req["selected"], edges) if req.get("selected") else []
    return dict(edges=edges, group=group)


def component(a, group):
    wanted = Counter(a[i].symbol for i in group)
    return next((hit for hit in adsorbates.candidates(a, wanted)
                 if {k-1 for k in hit["indices"]} == group), None)


def pairs(hit):
    return {tuple(sorted((hit["indices"][i],hit["indices"][j]))) for i,j in hit["bonds"]}


def outcome(initial, final, group, converged):
    before = component(initial, group)
    if not before:
        raise ValueError("目标必须是一个完整、有限的连通分子，请核对选中原子和周期边界")
    after = component(final, group)
    original = pairs(before)
    current = {tuple(sorted((e["i"]+1, e["j"]+1))) for e in bonds(final)
               if e["ads"] and (e["i"] in group or e["j"] in group)}
    same = (initial.get_chemical_symbols() == final.get_chemical_symbols()
            and after is not None and original == current)
    return dict(same=same, accepted=bool(converged and same),
                lost=sorted(original-current), gained=sorted(current-original),
                hit=after if same else None)


def reject_overlap(a):
    from catpipe_engine._chem.structure_filter import find_overlaps
    bad = find_overlaps(a)
    if bad:
        i, j, distance, _ = bad[0]
        raise ValueError(f"原子 {i+1} 和 {j+1} 重叠，间距 {distance:.3f} Å，请调整位置")


def optimize(req):
    from catpipe_engine import Engine, HPNN2Engine
    from catpipe_engine.constraints import height_limit, selection
    import numpy as np
    a = structure(req["frame"])
    if a.cell.volume <= 1e-8 or not all(a.pbc[:2]):
        raise ValueError("表面优化需要三维晶胞和周期性 a、b 方向")
    reject_overlap(a)
    group = indices(a, req["selected"])
    if not component(a, group):
        raise ValueError("选区不完整或出现周期链，请核对连通片段")
    fraction = float(req["fraction"])
    project.validate_value("fix_bottom_fraction", fraction, "fraction")
    fixed, _ = selection(a, fix_below=height_limit(fraction, None, "percent"))
    if any(fixed[i] for i in group):
        raise ValueError("选中原子被固定，请调整底层比例或输入约束")
    if not re.fullmatch(r"cuda(:[0-9]+)?", req["device"]):
        raise ValueError("设备须为 cuda 或 cuda:N")
    fmax, steps = float(req["fmax"]), int(req["steps"])
    project.validate_value("fmax", fmax, float)
    project.validate_value("steps", steps, int)
    model = Path(req["model"]).expanduser().resolve()
    if not model.is_file() or req.get("confirm") is not True:
        raise ValueError("请选择并确认可信的 PTH 文件")
    project.validate_value("d3", req["d3"], bool)
    calculator = HPNN2Engine if req.get("backend") == "hpnn2" else Engine
    engine = calculator(model, device=req["device"], batch_size=1, d3=req["d3"])
    result, = engine.optimize([a], fixed_indices=np.flatnonzero(fixed).tolist(), fmax=fmax, steps=steps)
    final = a.copy()
    final.positions[:] = result.positions
    if not np.isfinite(final.positions).all() or not np.isfinite([result.fmax,result.energy]).all():
        raise ValueError("优化返回非有限值")
    reject_overlap(final)
    status = outcome(a, final, group, result.converged)
    if status["accepted"]:
        hit = status["hit"]
        counts = Counter(final[i].symbol for i in group)
        status["matches"] = adsorbates.matches(hit, counts, adsorbates.audit_graphs())
        status["composition"] = " ".join(f"{s} {n}" for s,n in sorted(counts.items()))
    return dict(status, d3=req["d3"], frame=frame(final), energy=float(result.energy), fmax=float(result.fmax),
                steps=int(result.steps), converged=bool(result.converged))


if __name__ == "__main__":
    data = json.load(sys.stdin)
    result = optimize(data)
    print("RESULT "+json.dumps(result, allow_nan=False))
