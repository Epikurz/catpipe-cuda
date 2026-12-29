"""Extract finite adsorbates, preview connectivity and publish paired JSON revisions."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from uuid import uuid4

from catpipe_tools import library


def composition(text):
    from catpipe_tools.reactions import parse_formula
    words = text.strip().split()
    if len(words) == 1:
        counts = parse_formula(words[0])
    else:
        if not words or len(words) % 2 or len(set(words[::2])) != len(words)//2:
            raise ValueError("组成格式示例 C 1 O 1 H 1")
        counts = dict(zip(words[::2], map(int, words[1::2])))
    if set(counts) - set("CHON") or min(counts.values()) <= 0:
        raise ValueError("当前识别器支持 C、H、O、N，数量须为正整数")
    return Counter(counts)


def structure(filename, frame):
    from ase.io import read
    source = Path(filename).expanduser()
    if frame < 1:
        raise ValueError("帧号从 1 开始")
    with source.open() as stream:
        first = stream.readline().strip()
        second = stream.readline()
    if source.suffix.lower() == ".arc" or first.startswith("!BIOSYM"):
        fmt = "dmol-arc"
    elif source.suffix.lower() in (".xyz", ".extxyz") or (first.isdecimal() and "Lattice=" in second):
        fmt = "extxyz"
    else:
        fmt = "vasp"
    try:
        return read(source, format=fmt, index=frame-1)
    except (IndexError, StopIteration, ValueError, RuntimeError, AssertionError) as exc:
        raise ValueError(f"无法读取 {fmt} 第 {frame} 帧，请检查格式与帧号") from exc


def candidates(atoms, wanted):
    import networkx as nx
    import numpy as np
    from ase.data import covalent_radii
    from ase.neighborlist import neighbor_list
    from catpipe_engine._chem.bond_window import in_window, neighbor_cutoffs

    indices = [i for i, s in enumerate(atoms.get_chemical_symbols()) if s in "CHON"]
    if not indices:
        return []
    part = atoms[indices]
    if not np.isfinite(part.positions).all() or not np.isfinite(part.cell.array).all():
        raise ValueError("坐标或晶胞含非有限数值")
    radii = covalent_radii[part.numbers]
    graph = nx.Graph()
    graph.add_nodes_from(range(len(part)))
    offsets = {}
    conflicts = set()
    ii, jj, ss, dd = neighbor_list("ijSd", part, neighbor_cutoffs(part.numbers, radii))
    for i, j, shift, dist in zip(ii.tolist(), jj.tolist(), ss, dd):
        if not in_window(dist, radii[i]+radii[j], part.numbers[i] == part.numbers[j] == 1):
            continue
        if (i, j) in offsets and not np.array_equal(offsets[i, j], shift):
            conflicts.add(i)
        offsets[i, j] = shift
        offsets[j, i] = -shift
        graph.add_edge(i, j)
    hits = []
    symbols = part.get_chemical_symbols()
    for group in nx.connected_components(graph):
        if Counter(symbols[i] for i in group) != wanted or group & conflicts:
            continue
        # A nonzero net image shift around a cycle means an infinite periodic chain.
        first = min(group)
        images = {first: np.zeros(3, dtype=int)}
        for i, j in nx.bfs_edges(graph, first):
            images[j] = images[i] + offsets[i, j]
        edges = sorted(graph.subgraph(group).edges)
        if any(not np.array_equal(images[j]-images[i], offsets[i, j]) for i, j in edges):
            continue
        xyz = {i: part.positions[i]+images[i] @ part.cell.array for i in group}
        order = sorted(group, key=lambda i: (xyz[i][2], i))
        anchor = xyz[order[0]]
        coords = [[*(xyz[i]-anchor).tolist(), symbols[i]] for i in order]
        rows = [indices[i]+1 for i in order]
        bonds = [[order.index(i), order.index(j)] for i, j in edges]
        hits.append(dict(indices=rows, coords=coords, bonds=bonds, z=float(anchor[2])))
    return sorted(hits, key=lambda h: (-h["z"], h["indices"]))


def entry(hit, counts):
    xyz = hit["coords"]
    graph = dict(directed=False, multigraph=False, graph={}, nodes=[dict(id=a) for a in xyz],
                 links=[dict(source=xyz[i], target=xyz[j]) for i, j in hit["bonds"]])
    formula = "".join(s + (str(n) if n > 1 else "") for s, n in sorted(counts.items()))
    return dict(component={s: counts[s] for s in "CHON"}, formula=formula, graph=graph)


def audit_graphs():
    return json.loads((library.current()/"ads_graph.json").read_text())


def audit():
    from catpipe_tools.reactions import duplicate_species
    root = library.current()
    graphs = json.loads((root/"ads_graph.json").read_text())
    return dict(total=len(graphs), duplicates=duplicate_species(graphs), directory=str(root))


def matches(hit, counts, graphs):
    from catpipe_tools.reactions import graph_to_nx, _matcher
    graph = graph_to_nx(entry(hit, counts)["graph"])[0]
    return [name for name, other in graphs.items()
            if len(other["graph"]["nodes"]) == len(graph)
            and _matcher(graph, graph_to_nx(other["graph"])[0]).is_isomorphic()]


def inspect(req, optimized=None):
    name = req["name"].strip()
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_.()-]{0,79}", name) or "__conf" in name:
        raise ValueError("名称须以英文字母开头，不能使用保留字 __conf")
    counts = composition(req["composition"])
    if optimized is not None:
        from .sketch import structure as from_frame
        atoms = from_frame(optimized["frame"])
    else:
        atoms = structure(req["file"], int(req.get("frame", 1)))
    hits = candidates(atoms, counts)
    if optimized is not None:
        hits = [h for h in hits if h == optimized["hit"]]
    if not hits:
        raise ValueError("未找到组成匹配的独立连通分子，请检查组成、周期成链或键长")
    root = library.current()
    ads, graphs = [json.loads((root/f).read_text()) for f in ("ads.json", "ads_graph.json")]
    for hit in hits:
        hit["matches"] = matches(hit, counts, graphs)
    data = dict(name=name, exists=name in ads or name in graphs, hits=hits,
                revision=str(root), total=len(atoms), counts=dict(counts))
    data["token"] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    return data, ads, graphs


def preview(req):
    return inspect(req)[0]


def save(req, optimized=None):
    from catpipe_tools.reactions import _matcher, _validated_species
    if req.get("confirm") is not True:
        raise ValueError("请先确认写入")
    data, ads, graphs = inspect(req, optimized)
    if req.get("token") != data["token"]:
        raise ValueError("输入或库已变化，请重新预览")
    name = data["name"]
    mode = req["mode"]
    if mode not in (("replace", "append") if data["exists"] else ("new",)):
        raise ValueError("请选择新增、替换或追加构型")
    number = int(req["candidate"])
    if not 1 <= number <= len(data["hits"]):
        raise ValueError("请选择有效的分子编号")
    hit = data["hits"][number-1]
    item = entry(hit, Counter(data["counts"]))
    graph = _validated_species(name, item)
    if len(graph) == 1 and name != hit["coords"][0][3]:
        raise ValueError("单原子物种请直接用元素符号命名")
    if name == "CO_tilt":
        raise ValueError("CO_tilt 是内置构型，请在 CO 下追加构型")
    for other, ref in graphs.items():
        if len(ref["graph"]["nodes"]) != len(graph):
            continue
        if other != name and _matcher(graph, _validated_species(other, ref)).is_isomorphic():
            raise ValueError(f"键图已对应 {other}，请用该名称追加构型，避免识别歧义")
    key = name
    if mode == "append":
        if name not in graphs or not _matcher(graph, _validated_species(name, graphs[name])).is_isomorphic():
            raise ValueError("追加构型必须与原物种的元素和键图一致")
        variants = graphs[name].setdefault("conformers", [])
        idx = 1
        while f"{name}__conf{idx}" in ads:
            idx += 1
        key = f"{name}__conf{idx}"
        variants.append(key)
    else:
        previous = graphs.get(name, {})
        variants = previous.get("conformers", [])
        if variants or name == "CO":
            if not _matcher(graph, _validated_species(name, previous)).is_isomorphic():
                raise ValueError("已有其他构型，替换主构型时请保持键图一致")
        if variants:
            item["conformers"] = variants
        graphs[name] = item
    ads[key] = hit["coords"]
    target = publish(ads, graphs, Path(data["revision"]))
    return dict(name=name, key=key, directory=str(target), previous=data["revision"])


def publish(ads, graphs, previous):
    """Publish immutable file pairs with one atomic CURRENT switch."""
    if os.environ.get("CATPIPE_LIBRARY_REVISION"):
        raise ValueError("当前使用指定的只读库，请取消 CATPIPE_LIBRARY_REVISION 后再写入")
    home = library.home()
    home.mkdir(parents=True, exist_ok=True)
    lock = home / ".writing"
    lock.mkdir()
    try:
        if library.current() != previous:
            raise ValueError("吸附物库已更新，请重新预览")
        target = home / ("rev-"+uuid4().hex)
        with TemporaryDirectory(dir=home) as tmp:
            folder = Path(tmp)/"db"
            folder.mkdir()
            for filename, data in (("ads.json", ads), ("ads_graph.json", graphs)):
                (folder/filename).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
            folder.rename(target)
            pointer = Path(tmp)/"pointer"
            pointer.write_text(target.name+"\n")
            os.replace(pointer, home/"CURRENT")
            library.active = target
        return target
    finally:
        lock.rmdir()


def describe(hit):
    atoms = hit["coords"]
    names = [a[3]+str(i) for a, i in zip(atoms, hit["indices"])]
    links = "  ".join(f"{names[i]}–{names[j]}" for i, j in hit["bonds"]) or "无"
    return "\n".join(["同键图 " + (", ".join(hit.get("matches", [])) or "无"), f"锚点 {names[0]}   z = {hit['z']:.4f} Å   键 {links}"] +
                     [f"{n:8} {x:10.5f} {y:10.5f} {z:10.5f}" for n, (x,y,z,_) in zip(names, atoms)])


def relax_candidate(req, hit, draft):
    from . import project, sketch
    from .menu import ask, choose, pick
    plan = project.merge(draft.plan(), draft.data) if draft else {}
    calc = draft.data.get("calculator", {}) if draft else {}
    model = pick("可信 PTH 模型", ["*.pth"], (draft.model if draft else None) or "model.pth",
                 Path.home()/"models")
    device = ask("CUDA 设备", calc.get("device", "cuda:0"))
    d3 = choose("添加 DFT-D3 色散修正", ("y","n"), "y" if plan.get("with_D3",True) else "n") == "y"
    fraction = float(ask("按比例固定底部原子", draft.data.get("surface",{}).get("fix_bottom_fraction",.3) if draft else .3))
    fmax = float(ask("最大力 eV/Å", plan.get("ftol_opt", .05)))
    steps = int(ask("最大步数", plan.get("steps", 300)))
    print("  模型", model, "设备", device, "DFT-D3", "开启" if d3 else "关闭")
    if choose("确认进行单帧 HPNN 弛豫", ("y","n"), "n") != "y":
        return None
    result = sketch.optimize(dict(frame=sketch.load(req), selected=[i-1 for i in hit["indices"]],
                                  model=str(model), device=device, d3=d3, fraction=fraction,
                                  backend="hpnn2" if calc.get("backend") == "hpnn2" else "hpnn",
                                  fmax=fmax, steps=steps, confirm=True))
    print(f'  {result["steps"]} 步  E={result["energy"]:.6f} eV  Fmax={result["fmax"]:.5f} eV/Å')
    if not result["accepted"]:
        print("  不允许入库。收敛", result["converged"], "断开", result["lost"], "新增", result["gained"])
        return None
    print("  键图保持一致。")
    return result


def menu(draft=None):
    from .menu import ask, choose, pick
    file = pick("吸附物或表面结构", ["*.vasp", "POSCAR*", "*.arc", "*.extxyz", "*.xyz"], "POSCAR")
    req = dict(file=str(file), frame=ask("帧号", 1), name=ask("物种名称"),
               composition=ask("元素组成，例如 C 1 O 1 H 1"))
    result = preview(req)
    for i, hit in enumerate(result["hits"], 1):
        print(f"候选 {i}  "+describe(hit))
    number = int(ask("分子编号", 1))
    if not 1 <= number <= len(result["hits"]):
        raise ValueError("候选编号无效")
    optimized = None
    if choose("先在表面用 HPNN 优化并验证键图", ("y","n"), "n") == "y":
        optimized = relax_candidate(req, result["hits"][number-1], draft)
        if not optimized:
            return
        result = inspect(req, optimized)[0]
        number = 1
        print(describe(result["hits"][0]))
    same = result["hits"][number-1]["matches"]
    if same and result["name"] not in same:
        if len(same) != 1 or choose(f"同键图已有 {same}，改为追加到原物种", ("y","n"), "n") != "y":
            return
        req["name"] = same[0]
        check = inspect(req, optimized)[0]
        if check["revision"] != result["revision"] or check["hits"] != result["hits"]:
            raise ValueError("文件或库已改变，请重新预览")
        result = check
        mode = "append"
    elif result["exists"]:
        mode = {"1": "append", "2": "replace"}[choose("已存在，1 追加构型，2 替换主构型", ("1","2"), "1")]
    else:
        mode = "new"
    print(f"  {mode} {result['name']}  候选 {number}。新库会改变续算签名。")
    if choose("确认写入用户库", ("y","n"), "n") == "y":
        out = save(dict(req, token=result["token"], candidate=number, mode=mode, confirm=True), optimized)
        print("已写入", out["key"], out["directory"], "原库", out["previous"])
