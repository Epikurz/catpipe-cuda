"""Transactional SQLite snapshots of campaigns. No CUDA or ASE dependency."""
from contextlib import contextmanager
import csv
import hashlib
import json
import math
from pathlib import Path
import sqlite3

from .quality import LEVELS, eligible, grade

SCHEMA = """
CREATE TABLE runs (
 id INTEGER PRIMARY KEY, source TEXT UNIQUE NOT NULL, scope TEXT NOT NULL,
 model TEXT, slab TEXT, signature_json TEXT, surface_json TEXT, parent TEXT,
 stage TEXT, snapshot TEXT NOT NULL, indexed_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE species (
 run INTEGER REFERENCES runs ON DELETE CASCADE, name TEXT, state TEXT,
 energy_eV REAL, metadata TEXT, PRIMARY KEY(run,name)
);
CREATE TABLE reactions (
 run INTEGER REFERENCES runs ON DELETE CASCADE, name TEXT, type TEXT, state TEXT,
 attempts INTEGER, stop_reason TEXT, seconds REAL, metadata TEXT, PRIMARY KEY(run,name)
);
CREATE TABLE pairs (
 run INTEGER, reaction TEXT, priority INTEGER, is_index INTEGER, fs_index INTEGER,
 status TEXT, retried INTEGER, PRIMARY KEY(run,reaction,priority),
 FOREIGN KEY(run,reaction) REFERENCES reactions ON DELETE CASCADE
);
CREATE TABLE saddles (
 run INTEGER, reaction TEXT, key TEXT, priority INTEGER, fingerprint_group INTEGER,
 complete INTEGER, ts_eV REAL NOT NULL, quality TEXT, verified INTEGER, strict_verified INTEGER,
 strict_status TEXT, imaginary_cm1 REAL, evidence TEXT, ts_arc BLOB, downhill_arc BLOB,
 PRIMARY KEY(run,reaction,key),
 FOREIGN KEY(run,reaction) REFERENCES reactions ON DELETE CASCADE
);
CREATE INDEX reaction_energy ON saddles(reaction,ts_eV);
CREATE INDEX scope_index ON runs(scope);
PRAGMA application_id=1128481844;
PRAGMA user_version=1;
"""


def encode(data):
    return json.dumps(data, sort_keys=True, ensure_ascii=False, allow_nan=False)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def scope(signature, surface):
    """Only group identical prepared slabs, constraints, potentials and chemistry libraries."""
    data = [signature[key] for key in ("model", "ads", "graph", "dispersion")]
    data += [surface["checksum"], surface.get("fixed_indices", [])]
    return hashlib.sha256(encode(data).encode()).hexdigest()


def component(name):
    if not name or name in (".", "..") or Path(name).name != name or "\\" in name:
        raise ValueError(f"Unsafe archive component {name!r}")
    return name


@contextmanager
def database(path, *, write=False):
    uri = Path(path).resolve().as_uri() + ("?mode=rwc" if write else "?mode=ro")
    conn = sqlite3.connect(uri, uri=True, timeout=15)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        if write and not conn.execute("SELECT 1 FROM sqlite_master").fetchone():
            conn.executescript("BEGIN IMMEDIATE;\n" + SCHEMA + "COMMIT;")
        if (conn.execute("PRAGMA application_id").fetchone()[0] != 1128481844
                or conn.execute("PRAGMA user_version").fetchone()[0] != 1):
            raise ValueError(f"Not a supported CatPipe database: {path}")
        if write:
            conn.execute("BEGIN IMMEDIATE")
        else:
            conn.execute("BEGIN")
        yield conn
        conn.commit()
    finally:
        conn.close()


def register(conn, source, signature, summary, parent=None):
    surface = summary["surface"]
    old = conn.execute("SELECT id, scope FROM runs WHERE source=?", (source,)).fetchone()
    domain = scope(signature, surface)
    if old and old["scope"] != domain:
        raise ValueError(f"Source identity changed: {source}")
    if old:
        conn.execute("DELETE FROM runs WHERE id=?", (old["id"],))
    snapshot = hashlib.sha256(encode(summary).encode()).hexdigest()
    row = conn.execute("""INSERT INTO runs
        (id,source,scope,model,slab,signature_json,surface_json,parent,stage,snapshot)
        VALUES(?,?,?,?,?,?,?,?,?,?)""",
        (old["id"] if old else None, source, domain, signature["model"], surface["checksum"],
         encode(signature), encode(surface), parent, summary.get("stage"), snapshot))
    run = row.lastrowid
    for name, species in summary.get("species", {}).items():
        conn.execute("INSERT INTO species VALUES(?,?,?,?,?)",
                     (run, name, species["state"], species.get("energy"), encode(species)))
    return run


def frames(data):
    lines = data.splitlines()
    if not lines or not lines[0].startswith(b"!BIOSYM"):
        raise ValueError("Invalid TS ARC header")
    return [float(line.split()[-1]) for line in lines if line.strip().startswith(b"Energy ")]


def add_reaction(conn, run, row, attempts, hits, load):
    name = component(row["name"])
    conn.execute("INSERT INTO reactions VALUES(?,?,?,?,?,?,?,?)",
                 (run, name, row["type"], row["state"], row.get("attempts"), row.get("stop_reason"),
                  row.get("seconds"), encode(row)))
    for a in attempts:
        conn.execute("INSERT INTO pairs VALUES(?,?,?,?,?,?,?)",
                     (run, name, a["priority"], a.get("is_index"), a.get("fs_index"),
                      a.get("status"), int(bool(a.get("report", {}).get("retry")))))
    for h in hits:
        key = component(h["key"])
        g = grade(h)
        ts = load(f"good/{key}/TSstr.arc")
        down = load(f"verified/{key}/IS_TS_FS.arc") if g["verified"] else None
        energy = h["ts_eV"]
        for data, count in ((ts, 1), (down, 3)):
            if data is None:
                continue
            values = frames(data)
            if len(values) != count or not math.isclose(values[count//2], energy, abs_tol=1e-5, rel_tol=0):
                raise ValueError(f"{name}/{key}: inconsistent archived TS energy or frame count")
        if down is not None:
            middle = down.split(b"!DATE")
            if (len(middle) != 4 or len(ts.split(b"!DATE")) != 2
                    or ts.split(b"!DATE")[1].strip() != middle[2].split(b"Energy")[0].strip()):
                raise ValueError(f"{name}/{key}: downhill middle frame differs from TS")
        conn.execute("INSERT INTO saddles VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                     (run, name, key, h.get("priority"), h.get("group"), eligible(h), energy,
                      g["quality"], g["verified"], g["strict_verified"], g["strict_status"],
                      h.get("imaginary_cm1"), encode(h), ts, down))


def ingest(conn, root, source=None):
    root = Path(root).resolve()
    summary = read(root/"summary.json")
    signature = read(root/"signature.json")
    if signature["plan"] != read(root/"plan.json"):
        raise ValueError(f"Plan differs from signature in {root}")
    slab = root/"surface/surface.vasp"
    if hashlib.sha256(slab.read_bytes()).hexdigest() != summary["surface"]["checksum"]:
        raise ValueError(f"Surface checksum mismatch in {root}")
    run = register(conn, source or str(root), signature, summary, signature["plan"].get("retry_of"))
    for row in summary.get("jobs", []):
        folder = root/component(row["type"])/component(row["name"])
        hits, attempts = [], []
        if row.get("complete") and row["state"] not in ("blocked", "filtered"):
            report = read(folder/"summary.json")
            attempts = report.get("attempts", [])
            hits = read(folder/"good/index.json")
            counts = row.get("counts", {})
            if (len(hits) != counts.get("good", len(hits))
                    or len(attempts) != row.get("attempts", len(attempts))
                    or ("verified" in counts and sum(grade(h)["verified"] for h in hits) != counts["verified"])):
                raise ValueError(f"Inconsistent hit count at {folder}")
        add_reaction(conn, run, row, attempts, hits, lambda key: (folder/key).read_bytes())
    if read(root/"summary.json") != summary:
        raise ValueError(f"Checkpoint changed during import, retry: {root}")
    return run


def sync(path, roots):
    with database(path, write=True) as conn:
        return [ingest(conn, root) for root in roots]


def runs(conn):
    return [dict(row) for row in conn.execute("""
        SELECT r.id,r.source,r.stage,r.parent,r.scope,r.indexed_at,
               count(j.name) reactions,coalesce(sum(j.state='verified'),0) verified
        FROM runs r LEFT JOIN reactions j ON r.id=j.run GROUP BY r.id ORDER BY r.id""")]


def winners(conn, quality="verified", *, name=None, run=None, domain=None):
    if quality not in LEVELS:
        raise ValueError("Unknown quality")
    where = ["s.complete=1"]
    if quality != "good":
        where.append("s." + quality + "=1")
    params = []
    for key, value in (("s.reaction", name), ("s.run", run), ("r.scope", domain)):
        if value is not None:
            where.append(key + "=?")
            params.append(value)
    sql = """SELECT * FROM (
      SELECT r.scope,s.reaction,s.ts_eV,s.quality,s.imaginary_cm1,s.run,s.key,s.priority,r.source,
             row_number() OVER (PARTITION BY r.scope,s.reaction
                                ORDER BY s.ts_eV,r.source,s.key) AS pos
      FROM saddles s JOIN runs r ON r.id=s.run WHERE """ + " AND ".join(where) + """
      ) WHERE pos=1 ORDER BY scope,reaction"""
    return [{k: row[k] for k in row.keys() if k != "pos"} for row in conn.execute(sql, params)]


def export(conn, rows, out, quality):
    """Export portable structures from the database, even after moving a campaign."""
    if not rows:
        raise ValueError(f"No {quality} saddles found")
    out.mkdir(parents=True)
    with (out/f"best_{quality}_ts.csv").open("x", newline="") as stream, (
            out/f"all_best_{quality}_ts.arc").open("xb") as arc:
        writer = csv.DictWriter(stream, ["frame", *rows[0], "path"])
        writer.writeheader()
        arc.write(b"!BIOSYM archive 2\nPBC=ON\n")
        for frame, item in enumerate(rows, 1):
            data = conn.execute("""SELECT ts_arc,downhill_arc,evidence FROM saddles
                WHERE run=? AND reaction=? AND key=?""",
                (item["run"], item["reaction"], item["key"])).fetchone()
            folder = out/component(item["scope"])/component(item["reaction"])
            folder.mkdir(parents=True)
            (folder/"TSstr.arc").write_bytes(data["ts_arc"])
            (folder/"result.json").write_text(data["evidence"]+"\n")
            if data["downhill_arc"]:
                (folder/"IS_TS_FS.arc").write_bytes(data["downhill_arc"])
            arc.write(data["ts_arc"].split(b"\n", 2)[2])
            writer.writerow(dict(item, frame=frame, path=str(folder.relative_to(out))))
