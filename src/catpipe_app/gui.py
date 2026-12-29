"""Local campaign viewer and authenticated project workbench."""
import csv
import secrets
import subprocess
import sys
import threading
from . import workbench, status
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import webbrowser
from zipfile import ZipFile, BadZipFile

from . import project


def read(root, *parts):
    path = root.joinpath(*parts).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Invalid result path")
    return path.read_text(encoding="utf-8")


def arc(text):
    frames = []
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "Energy":
            frames.append(dict(energy=float(fields[-1]), atoms=[]))
        elif fields[0] == "PBC" and len(fields) == 7:
            from ase.geometry import cellpar_to_cell
            frames[-1]["cell"] = cellpar_to_cell(list(map(float, fields[1:]))).tolist()
        elif len(fields) >= 5 and fields[4] == "CORE":
            frames[-1]["atoms"].append([fields[0], *map(float, fields[1:4])])
    if not frames or any(not f["atoms"] for f in frames):
        raise ValueError("Incomplete ARC")
    return frames


def movie(text, ts):
    lines = iter(text.splitlines())
    frames = []
    for count in lines:
        if not count.strip():
            continue
        next(lines, None)
        rows = [next(lines, "").split() for _ in range(int(count))]
        if [r[0] for r in rows] != [a[0] for a in ts["atoms"]]:
            raise ValueError("Movie and TS differ")
        frames.append([[r[0], *map(float, r[1:4])] for r in rows])
    return frames


class Campaign:
    def __init__(self, root):
        root = root.resolve()
        if not (root / "summary.json").exists() and (root / "catpipe.toml").is_file():
            config = root / "catpipe.toml"
            root = project.output_path(config, project.config(config)).resolve()
        self.root = root
        self.archive = {}
        if root.suffix.lower() == ".zip" and root.is_file():
            try:
                with ZipFile(root) as archive:
                    def load(name):
                        if archive.getinfo(name).file_size > 32 * 1024**2:
                            raise ValueError("Oversized archive entry")
                        return archive.read(name).decode("utf-8")
                    self.export(load)
            except BadZipFile as exc:
                raise ValueError("Invalid ZIP archive") from exc
        elif (root / "summary.json").is_file():
            self.jobs()
        else:
            self.export(lambda name: read(root, name))

    def export(self, load):
        for level in ("verified", "strict_verified", "good"):
            try:
                table = load(f"best_{level}_ts.csv")
            except (FileNotFoundError, KeyError):
                continue
            break
        else:
            raise ValueError("请指定含 summary.json 的输出目录或最佳 TS 导出目录")
        self.level = level
        rows = csv.DictReader(table.splitlines())
        frames = arc(load(f"all_best_{level}_ts.arc"))
        for row in rows:
            idx = int(row["frame"]) - 1
            if not 0 <= idx < len(frames):
                raise ValueError("Invalid exported frame")
            ts = frames[idx]
            if abs(ts["energy"] - float(row["ts_eV"])) > 1e-5:
                raise ValueError("CSV and ARC energies differ")
            name = row["reaction"]
            if name in self.archive:
                raise ValueError("Duplicate reaction in export, use one surface and model")
            quality = row.get("quality") or level
            record = dict(key=row["key"], quality=quality, verified=quality in ("verified", "strict_verified"), ts=ts,
                          imaginary=float(row["imaginary_cm1"]) if row["imaginary_cm1"] else None)
            if row.get("path"):
                try:
                    path = load(row["path"] + "/IS_TS_FS.arc")
                except (FileNotFoundError, KeyError):
                    pass
                else:
                    start, peak, end = arc(path)
                    if abs(peak["energy"] - ts["energy"]) > 1e-5:
                        raise ValueError("Endpoint archive does not match TS")
                    record.update(start=start, end=end)
            self.archive[name] = record
        if not self.archive:
            raise ValueError("Empty export")

    def jobs(self):
        if self.archive:
            return [dict(name=name, state=item["quality"], complete=True) for name, item in self.archive.items()]
        summary = json.loads(read(self.root, "summary.json"))
        if summary.get("jobs"):
            return summary["jobs"]
        # Preparation and adsorption-only campaigns have no reaction records.
        return [dict(name=name, type="adsorption", state=row["state"],
                     complete=row["state"] in ("ready", "empty"))
                for name, row in summary.get("species", {}).items()]

    def overview(self):
        fields = ("name", "type", "state", "verified_groups", "good_groups", "attempts",
                  "target_count", "complete", "stop_reason", "reason", "seconds")
        return dict(name=self.root.name, archive=bool(self.archive), level=getattr(self, "level", None),
                    jobs=[{k: j.get(k) for k in fields} for j in self.jobs()])

    def detail(self, idx):
        job = self.jobs()[idx]
        if self.archive:
            return [self.archive[job["name"]]]
        if job.get("type") == "adsorption":
            if job["state"] != "ready":
                return []
            frame, = arc(read(self.root, "species", job["name"], "best.arc"))
            return [dict(key="best", adsorption=frame)]
        folder = Path(job["type"]) / job["name"]
        try:
            items = json.loads(read(self.root, folder, "good/index.json"))
        except FileNotFoundError:
            return []
        result = []
        for item in items:
            key = item["key"]
            good = folder / "good" / key
            verified = bool((item.get("verification") or {}).get("verified"))
            if verified:
                start, ts, end = arc(read(self.root, folder, "verified", key, "IS_TS_FS.arc"))
            else:
                start, end = arc(read(self.root, good, "uncm.arc"))
                ts, = arc(read(self.root, good, "TSstr.arc"))
            try:
                animation = movie(read(self.root, good, "freq/movie.xyz"), ts)
            except (FileNotFoundError, ValueError, IndexError):
                animation = []
            from catpipe_tools.quality import grade
            result.append(dict(key=key, quality=grade(item)["quality"], verified=verified, start=start, ts=ts, end=end,
                               group=item.get("group"), imaginary=item.get("imaginary_cm1"),
                               fmax=item.get("dimer_fmax"), movie=animation))
        return sorted(result, key=lambda r: r["ts"]["energy"])


def elements():
    from ase.data import chemical_symbols, covalent_radii
    from ase.data.colors import jmol_colors
    return {symbol: ["#" + "".join(f"{round(x*255):02x}" for x in rgb), float(radius)]
            for symbol, rgb, radius in zip(chemical_symbols, jmol_colors, covalent_radii)}


def server(campaigns, port, token=None, config=None):
    jobs = workbench.Jobs()
    cache = {}
    status_lock = threading.Lock()
    guard = threading.Lock()
    # Catalog enumeration is read-only. Serialize it with ADS publication, but
    # let it run alongside job submission after opening/saving a project.
    catalog_guard = threading.Lock()

    sketches = {}

    def execute(r):
        action = r["action"]
        if action in ("sketch-load", "sketch-graph", "sketch-opt"):
            from . import sketch
            if action == "sketch-load":
                return sketch.load(r)
            if action == "sketch-graph":
                return sketch.inspect(r)
            if r.get("confirm") is not True:
                raise ValueError("请确认使用可信模型")
            if not guard.acquire(blocking=False):
                raise ValueError("工作台正在执行其他操作")
            try:
                if jobs.poll().get("code", 0) is None:
                    raise ValueError("请等待当前工作台任务结束")
                proc = subprocess.run([sys.executable, "-m", "catpipe_app.sketch"],
                                      input=json.dumps(r), capture_output=True, text=True)
                if proc.returncode or "RESULT " not in proc.stdout:
                    raise ValueError((proc.stderr or proc.stdout or "弛豫失败")[-1200:])
                result = json.loads(proc.stdout.rsplit("RESULT ", 1)[1])
                if result["accepted"]:
                    ticket = secrets.token_urlsafe(24)
                    if len(sketches) >= 8:
                        del sketches[next(iter(sketches))]
                    sketches[ticket] = result
                    result["ticket"] = ticket
                return result
            finally:
                guard.release()
        if action in ("surface-scan", "surface-preview", "surface-save", "surface-open", "surface-status"):
            from . import surfaces
            return surfaces.workbench(r)
        if action == "ads-audit":
            from . import adsorbates
            return adsorbates.audit()
        if action in ("ads-preview", "ads-save"):
            from . import adsorbates
            with catalog_guard, guard:
                if action == "ads-save" and jobs.poll().get("code", 0) is None:
                    raise ValueError("请等待工作台任务结束后更新吸附物库")
                if "ticket" in r:
                    result = sketches.get(r["ticket"])
                    if not result or not result["accepted"]:
                        raise ValueError("请重新优化并核对键图")
                    r["composition"] = result["composition"]
                    if action == "ads-preview":
                        return adsorbates.inspect(r, result)[0]
                    saved = adsorbates.save(r, result)
                    del sketches[r["ticket"]]
                    return saved
                return adsorbates.preview(r) if action == "ads-preview" else adsorbates.save(r)
        if action == "meta":
            return dict(workbench.metadata(), config=str(config or ""), first=str(campaigns[0].root) if campaigns else "")
        if action == "browse":
            return workbench.browse(r["path"])
        if action == "open":
            return workbench.describe(workbench.draft(r))
        if action == "catalog":
            with catalog_guard:
                return workbench.edit(r)
        if action in ("save", "preview", "slab", "catalog-save"):
            with guard:
                return workbench.edit(r)
        if action == "attach":
            campaign = Campaign(workbench.path(r["path"]))
            profile_root = "" if campaign.archive else str(campaign.root)
            with guard:
                for index, old in enumerate(campaigns):
                    if old.root == campaign.root:
                        campaigns[index] = campaign
                        return dict(index=index, profileRoot=profile_root)
                campaigns.append(campaign)
                return dict(index=len(campaigns)-1, profileRoot=profile_root)
        if action == "poll":
            return jobs.poll()
        if action == "interrupt":
            return jobs.interrupt(r)
        if action == "status":
            root = workbench.path(r["root"])
            with status_lock:
                if root not in cache:
                    cache.clear()
                    cache[root] = status.Events()
                info = status.report(root, events=cache[root], gpu=True)
                return dict(info=info, text=status.render(info, details=True))
        if action == "profiles":
            from .profiles import analyze
            return analyze(workbench.path(r["root"]), r["quality"], r["queries"], int(r["depth"]))
        if action == "report":
            folder = workbench.path(r["folder"])
            return dict(paths=json.loads(read(folder, "pathways.json")),
                        summary=json.loads(read(folder, "analysis_manifest.json")))
        if not guard.acquire(blocking=False):
            raise ValueError("工作台忙，请稍后重试")
        try:
            return jobs.start(r)
        finally:
            guard.release()

    assets = Path(__file__).with_name("web")
    files = {"surfaces.js": ("surfaces.js", "text/javascript"), "pes.js": ("pes.js", "text/javascript"), "catalog.js": ("catalog.js", "text/javascript"), "sketch.js": ("sketch.js", "text/javascript"), "desk.js": ("desk.js", "text/javascript"), "desk.css": ("desk.css", "text/css"), "": ("index.html", "text/html"), "app.js": ("app.js", "text/javascript"),
             "app.css": ("app.css", "text/css")}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            host = self.headers.get("Host")
            if (not token or self.path != "/work"
                    or host not in {f"{h}:{self.server.server_port}" for h in ("localhost", "127.0.0.1")}
                    or self.headers.get("Origin") != f"http://{host}"
                    or self.headers.get_content_type() != "application/json"
                    or not secrets.compare_digest(self.headers.get("X-CatPipe", "").encode(), token.encode())):
                return self.send_error(403)
            try:
                n = int(self.headers.get("Content-Length", 0))
                if not 0 < n <= 1024**2:
                    return self.send_error(413)
                payload = execute(json.loads(self.rfile.read(n)))
                data = json.dumps(payload, allow_nan=False).encode()
                self.send_response(200)
            except Exception as exc:
                data = json.dumps({"error": str(exc)}).encode()
                self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.headers.get("Host") not in {
                    f"{h}:{self.server.server_port}" for h in ("localhost", "127.0.0.1")}:
                return self.send_error(403)
            route = self.path[1:]
            mime = "application/json"
            try:
                if route in files:
                    filename, mime = files[route]
                    data = (assets / filename).read_bytes()
                else:
                    parts = route.split("/")
                    if route == "elements":
                        payload = elements()
                    elif route == "projects":
                        payload = [c.overview() for c in campaigns]
                    elif len(parts) == 3 and parts[0] == "detail" and all(
                            x.isdecimal() for x in parts[1:]):
                        payload = campaigns[int(parts[1])].detail(int(parts[2]))
                    else:
                        return self.send_error(404)
                    data = json.dumps(payload, allow_nan=False).encode()
            except IndexError:
                return self.send_error(404)
            except (OSError, ValueError, TypeError, KeyError):
                return self.send_error(422, "Result unavailable or incomplete")
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(data)

    if not 0 <= port <= 65535:
        raise ValueError("Invalid port")
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(roots, port, launch):
    token = secrets.token_urlsafe(24)
    try:
        elements()
    except ImportError as exc:
        raise ValueError("Install catpipe-cuda[arc] for the GUI") from exc
    config = None
    if not roots and any(Path(name).is_file() for name in ("catpipe.toml", "summary.json")):
        roots = [Path.cwd()]
    campaigns = []
    for root in roots:
        candidate = root if root.suffix == ".toml" else root/"catpipe.toml"
        if candidate.is_file():
            config = candidate.resolve()
            root = project.output_path(config, project.config(config))
            if not (root/"summary.json").is_file():
                continue
        campaigns.append(Campaign(root))
    with server(campaigns, port, token, config) as http:
        url = f"http://127.0.0.1:{http.server_port}/#{token}"
        print(f"CatPipe CUDA   {url}   Ctrl+C to stop workbench", flush=True)
        if launch:
            webbrowser.open(url)
        try:
            http.serve_forever()
        except KeyboardInterrupt:
            pass
