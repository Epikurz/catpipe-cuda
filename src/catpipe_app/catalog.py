"""Reusable reaction libraries and project selection, shared by menu and GUI."""
from copy import deepcopy
from pathlib import Path

from catpipe_tools import library
from catpipe_tools.plans import enumerate_plan, sides, write_json
from . import menu, project

KINDS = ("dissociate", "transfer", "diffuse")
LABELS = dict(dissociate="解离", transfer="转移", diffuse="扩散")


def rows(plan):
    for key in (*KINDS, "migration"):
        for row in plan.get(key, []):
            yield ("diffuse" if key == "migration" else key), row


def group(items):
    plan = {}
    for kind, row in items:
        plan.setdefault(kind, []).append(row)
    return plan


def describe(kind, row):
    left, right = sides(kind, row)
    if kind == "diffuse":
        return left[0] + " 扩散"
    return " + ".join(left) + " → " + " + ".join(right)


def build(draft, filename="", both=False):
    if type(both) is not bool:
        raise ValueError("反向转移选项无效")
    if filename:
        plan = menu.read_json(Path(filename).expanduser())
        missing = []
    else:
        plan, missing = enumerate_plan(library.ADS, library.GRAPH, kinds=KINDS, both=both)
    unique = {menu.identity(k, r): (k, r) for k, r in rows(plan)}
    if not unique:
        raise ValueError("反应库为空")
    project.validate_plan(group(unique.values()))
    current = {menu.identity(k, r): (k, r) for k, r in rows(draft.plan())}
    defaults = {menu.identity(k, r) for k, r in rows(menu.read_json(project.DATA/"network-131.json"))}
    entries = []
    for key, (kind, row) in (unique | current).items():
        left, right = sides(kind, row)
        entries.append(dict(kind=kind, row=row, label=describe(kind, row),
                            species=sorted(set(left+right)), selected=key in current,
                            member=key in unique, standard=key in defaults))
    return dict(entries=entries, plan=group(unique.values()), missing=missing)


def apply(draft, selection):
    """Preserve existing per-task settings and separate new tasks for incremental export."""
    if not isinstance(selection, dict) or set(selection) - set(KINDS):
        raise ValueError("无效的反应选择")
    wanted = {menu.identity(k, r) for k, r in rows(selection)}
    edited = deepcopy(draft)
    for source in (edited.base, edited.extra):
        for kind in (*KINDS, "migration"):
            if kind in source:
                source[kind] = [r for r in source[kind] if menu.identity(kind, r) in wanted]
                if not source[kind]:
                    del source[kind]
    if wanted:
        edited.append(selection)
    draft.changed |= edited.plan() != draft.plan()
    draft.base, draft.extra = edited.base, edited.extra


def save(path, plan):
    if not isinstance(plan, dict) or set(plan) - set(KINDS):
        raise ValueError("请仅保存反应条目")
    if not any(plan.values()):
        raise ValueError("请先选择反应")
    project.validate_plan(plan)
    write_json(Path(path).expanduser(), plan)


def indices(text, visible):
    if text == "all":
        return set(visible)
    result = set()
    for part in text.replace(",", " ").split():
        start, _, end = part.partition("-")
        a, b = int(start), int(end or start)
        if not 1 <= a <= b <= len(visible):
            raise ValueError("序号超出筛选范围")
        result.update(visible[a-1:b])
    return result


def select(draft):
    mode = menu.numbered("反应库", ["按当前吸附物库重新生成", "打开已保存的反应库 JSON"])
    if not mode:
        return
    filename = menu.pick("反应库", ["*.json"], "reaction-library.json") if mode == 2 else ""
    both = mode == 1 and menu.choose("同时生成反向转移", ("y", "n"), "n") == "y"
    result = build(draft or menu.Draft({}, {}), filename, both)
    entries = result["entries"]
    if result["missing"]:
        print("  未单独枚举的坐标条目", *result["missing"])
    chosen = {i for i, e in enumerate(entries) if e["selected"]}
    visible = list(range(len(entries)))
    page = 0
    while True:
        print(f"  库内 {sum(e['member'] for e in entries)} 条，筛选 {len(visible)} 条，已选 {len(chosen)} 条")
        for n, i in enumerate(visible[page:page+15], page+1):
            e = entries[i]
            print(f"  {n:4} [{'x' if i in chosen else ' '}] {LABELS[e['kind']]} {e['row'].get('X','')} {e['label']}",
                  "" if e["member"] else "（仅项目）")
        print("  n/p 翻页，f CO 或 f 解离 等精确筛选，f 清除筛选，+ 1,3-6 勾选，- 2 移除")
        print("  all 全选筛选结果，none 移除筛选结果，save 保存整库，export 保存已选，ok 应用到草稿，q 返回")
        cmd = menu.ask("反应库", "q")
        try:
            if cmd == "q":
                return
            if cmd in ("n", "p"):
                page = max(0, min(page + (15 if cmd == "n" else -15), max(0, (len(visible)-1)//15*15)))
            elif cmd == "f" or cmd.startswith("f "):
                terms = cmd.split()[1:]
                visible = [i for i, e in enumerate(entries) if all(
                    t in [*e["species"], LABELS[e["kind"]], e["row"].get("X","")+"转移"] for t in terms)]
                page = 0
            elif cmd in ("save", "export"):
                plan = result["plan"] if cmd == "save" else group(
                    (entries[i]["kind"], entries[i]["row"]) for i in sorted(chosen))
                save(menu.ask("另存到新文件", "reaction-library.json" if cmd == "save" else "reactions.json"), plan)
                print("  已保存")
            elif cmd == "ok":
                if draft is None:
                    print("  请用 export 导出，或先新建项目。")
                elif menu.choose("用已选反应更新草稿，未勾选反应将移除", ("y","n"), "n") == "y":
                    apply(draft, group((entries[i]["kind"], entries[i]["row"]) for i in sorted(chosen)))
                    return
            elif cmd in ("all", "none") or cmd.startswith(("+", "-")):
                picked = indices("all" if cmd in ("all", "none") else cmd[1:], visible)
                if cmd == "all" or cmd.startswith("+"):
                    chosen.update(picked)
                else:
                    chosen.difference_update(picked)
            else:
                print("  无效指令")
        except (ValueError, OSError) as exc:
            print(" ", exc)
