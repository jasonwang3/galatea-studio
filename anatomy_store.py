"""Compile reviewed UTF-8 studio notes into a portable read-only SQLite catalogue."""

import json
import re
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parent
DB = ROOT / "anatomy.sqlite3"
SCHEMA = 3
SUBJECTS = ("anatomy", "skeleton", "muscles", "expression", "dimensional", "anime", "sculpture", "texturing")
REGIONS = ("eyes", "ears", "nose", "mouth", "contour", "hands", "feet", "trunk")
FIELDS = ("结构", "造型", "检查", "修形", "来源")


def read_subject(path):
    """The first paragraph is prompt-safe. Examples and bibliography stay on the desktop."""
    title, *sections = path.read_text(encoding="utf8").strip().split("\n## ")
    subject = title.removeprefix("# ").strip()
    if not title.startswith("# ") or not subject or "\n" in subject or not sections:
        raise ValueError(f"{path.name} 缺少学科标题或章节")
    rows = {}
    for section in sections:
        heading, _, content = section.strip().partition("\n")
        slug, _, name = heading.partition(" ")
        key = f"{path.stem}.{slug}"
        if not re.fullmatch("[a-z]+", slug) or key in rows or not name.strip():
            raise ValueError(f"{path.name} 章节键重复或标题无效 {heading}")
        body, _, bibliography = content.partition("\n### 来源\n")
        summary, _, detail = body.strip().partition("\n\n")
        if not summary.strip() or "\n" in summary or not detail.strip() or not bibliography.strip():
            raise ValueError(f"{key} 需要单行摘要、正文和来源")
        sources = []
        for line in bibliography.strip().splitlines():
            link = re.fullmatch(r"- \[([^\]]+)\]\((https://[^\s]+)\)", line)
            if not link or not link[1].strip() or not urlsplit(link[2]).hostname:
                raise ValueError(f"{key} 来源标题或链接无效 {line}")
            sources.append({"title": link[1], "url": link[2]})
        digest = sha256((title + "\n## " + section.strip()).encode()).hexdigest()
        rows[key] = {
            "key": key,
            "subject": subject,
            "name": name.strip(),
            "summary": summary.strip(),
            "detail": detail.strip(),
            "sources": sources,
            "version": digest[:12],
        }
    return rows


def read_lessons(folder):
    notes = {}
    for subject in SUBJECTS:
        notes.update(read_subject(folder / f"{subject}.md"))
    return notes


def read_card(path):
    raw = path.read_text(encoding="utf8")
    title, *sections = raw.strip().split("\n## ")
    fields = {}
    for section in sections:
        key, _, value = section.partition("\n")
        if key not in FIELDS or key in fields or not value.strip():
            raise ValueError(f"{path.name} 段落重复、未知或为空")
        fields[key] = value.strip()
    if set(fields) != set(FIELDS) or not title.startswith("# ") or not title[2:].strip():
        raise ValueError(f"{path.name} 缺少标题或必需段落")
    sources = [line.removeprefix("- ") for line in fields["来源"].splitlines()]
    if not all(url.startswith("https://") for url in sources):
        raise ValueError(f"{path.name} 来源链接不完整")
    return (
        path.stem,
        title[2:].strip(),
        *(fields[k] for k in FIELDS[:-1]),
        json.dumps(sources),
        sha256(raw.encode()).hexdigest(),
    )


def read_studies(folder):
    records = json.loads((folder / "studies.json").read_text(encoding="utf8"))
    seen = set()
    for row in records:
        file = row["file"]
        path = folder / "studies" / file
        if (
            Path(file).name != file
            or path.suffix not in {".jpg", ".png"}
            or file in seen
            or path.is_symlink()
            or not path.is_file()
            or sha256(path.read_bytes()).hexdigest() != row["sha256"]
        ):
            raise ValueError(f"图例文件无效或内容已改变 {file}")
        if (
            not set(row["regions"]) <= set(REGIONS)
            or not row["regions"]
            or not all(row[k].strip() for k in ("credit", "caption", "name"))
            or (row["kind"] != "错误案例" and not row["url"].startswith("https://"))
        ):
            raise ValueError(f"图例说明或来源不完整 {file}")
        seen.add(file)
    for region in REGIONS:
        if {r["kind"] for r in records if region in r["regions"]} != {"艺术解剖", "雕塑案例", "错误案例"}:
            raise ValueError(f"图例类型不全 {region}")
    return records


def compile_notes(connection, folder):
    cards = [read_card(folder / (k + ".md")) for k in REGIONS]
    entries = read_lessons(folder.parent / "disciplines")
    with connection:
        connection.execute(
            "CREATE TABLE anatomy(region TEXT PRIMARY KEY,title TEXT,structure TEXT,ideal TEXT,audit TEXT,repair TEXT,sources TEXT,digest TEXT)"
        )
        connection.executemany("INSERT INTO anatomy VALUES(?,?,?,?,?,?,?,?)", cards)
        connection.execute("CREATE TABLE studies(id INTEGER PRIMARY KEY, entry TEXT NOT NULL)")
        connection.executemany(
            "INSERT INTO studies(entry) VALUES(?)",
            [(json.dumps(row, ensure_ascii=False),) for row in read_studies(folder.parent)],
        )
        connection.execute("CREATE TABLE lessons(topic TEXT PRIMARY KEY, entry TEXT NOT NULL)")
        connection.executemany(
            "INSERT INTO lessons VALUES(?,?)",
            [(key, json.dumps(row, ensure_ascii=False)) for key, row in entries.items()],
        )
        connection.execute(f"PRAGMA user_version={SCHEMA}")


def build(path):
    with closing(sqlite3.connect(path)) as db:
        compile_notes(db, ROOT / "knowledge/anatomy")


def lessons(database=DB):
    if not database.exists():
        return read_lessons(ROOT / "knowledge/disciplines")
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        if db.execute("PRAGMA user_version").fetchone()[0] != SCHEMA:
            raise ValueError("专业知识库版本不兼容")
        return {key: json.loads(row) for key, row in db.execute("SELECT topic,entry FROM lessons ORDER BY rowid")}


def catalogue(database=DB):
    if not database.exists():
        return read_studies(ROOT / "knowledge")
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        return [json.loads(r[0]) for r in db.execute("SELECT entry FROM studies ORDER BY id")]


def retrieve(keys, database=DB):
    keys = tuple(keys)
    if not keys:
        return {}
    packaged = database.exists()
    if packaged:
        conn = sqlite3.connect(database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    else:
        conn = sqlite3.connect(":memory:")
    with closing(conn):
        if not packaged:
            compile_notes(conn, ROOT / "knowledge/anatomy")
        if conn.execute("PRAGMA user_version").fetchone()[0] != SCHEMA:
            raise ValueError("解剖知识库版本不兼容")
        conn.row_factory = sqlite3.Row
        marks = ",".join("?" for key in keys)
        rows = {
            row["region"]: dict(row)
            for row in conn.execute(f"SELECT * FROM anatomy WHERE region IN ({marks})", keys)
        }
    if set(rows) != set(keys):
        raise ValueError("缺少解剖知识条目")
    return {k: rows[k] for k in keys}


if __name__ == "__main__":
    import sys

    build(Path(sys.argv[1]))
