import csv
import logging
import os
import re
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv()

logger = logging.getLogger("hb801_research_assistant")

CSV_PATH = Path(__file__).parent / "data" / "HBBiblio_Jun2026_Master.csv"
BIBLIO_DB_PATH = Path(__file__).parent / "data" / "biblio.db"
STATIC_DIR = Path(__file__).parent / "static"
ABSTRACT_EXCERPT_LEN = 250
CORPUS_LAST_UPDATED = "June 2026"

_db: sqlite3.Connection = None


class ExportRequest(BaseModel):
    ids: list[str] = []
    format: str = "csv"
    style: str = "chicago"


def _build_db() -> sqlite3.Connection:
    if BIBLIO_DB_PATH.exists() and CSV_PATH.exists():
        try:
            if BIBLIO_DB_PATH.stat().st_mtime >= CSV_PATH.stat().st_mtime:
                conn = sqlite3.connect(str(BIBLIO_DB_PATH), check_same_thread=False)
                conn.row_factory = sqlite3.Row
                if conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0] > 0:
                    logger.info("Reusing existing biblio.db")
                    return conn
                conn.close()
        except Exception:
            pass

    if BIBLIO_DB_PATH.exists():
        BIBLIO_DB_PATH.unlink()
    conn = sqlite3.connect(str(BIBLIO_DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row

    conn.execute("""
        CREATE TABLE entries (
            rowid        INTEGER PRIMARY KEY,
            serial_no    TEXT,
            type         TEXT,
            author1_last TEXT,
            author1_first TEXT,
            author2_last TEXT,
            author2_first TEXT,
            author3_last TEXT,
            author3_first TEXT,
            author4_last TEXT,
            author4_first TEXT,
            editor1_last TEXT,
            editor1_first TEXT,
            editor2_last TEXT,
            editor2_first TEXT,
            editor3_last TEXT,
            editor3_first TEXT,
            title        TEXT,
            city         TEXT,
            publisher    TEXT,
            year         INTEGER,
            abstract     TEXT,
            url          TEXT,
            book_title   TEXT,
            journal      TEXT,
            volume       TEXT,
            issue        TEXT,
            page_start   TEXT,
            page_end     TEXT
        )
    """)

    conn.execute("""
        CREATE VIRTUAL TABLE entries_fts USING fts5(
            title,
            abstract,
            authors,
            venue,
            tokenize='unicode61'
        )
    """)

    with open(CSV_PATH, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = []
        for rec in reader:
            year_raw = rec.get("Year", "").strip()
            try:
                year = int(year_raw)
                if year <= 0:
                    year = None
            except ValueError:
                year = None

            url = (
                rec.get("WebpageMetadata(UpdatedJun2024)", "").strip()
                or rec.get("WebpageMetadata(PreJun2024)", "").strip()
                or ""
            )

            rows.append((
                rec.get("sNo", ""),
                rec.get("Type", ""),
                rec.get("LastName_1stAuthor", ""),
                rec.get("FirstName_1stAuthor", ""),
                rec.get("LastName_2ndAuthor", ""),
                rec.get("FirstName_2ndAuthor", ""),
                rec.get("LastName_3rdAuthor", ""),
                rec.get("FirstName_3rdAuthor", ""),
                rec.get("LastName_4thAuthor", ""),
                rec.get("FirstName_4thAuthor", ""),
                rec.get("LastName_1stEditor", ""),
                rec.get("FirstName_1stEditor", ""),
                rec.get("LastName_2ndEditor", ""),
                rec.get("FirstName_2ndEditor", ""),
                rec.get("LastName_3rdEditor", ""),
                rec.get("FirstName_3rdEditor", ""),
                rec.get("Title", ""),
                rec.get("City", ""),
                rec.get("Publisher", ""),
                year,
                rec.get("Abstract", ""),
                url,
                rec.get("Title_Book", ""),
                rec.get("Title_Journal", ""),
                rec.get("Vol_Journal", ""),
                rec.get("Issue_Journal", ""),
                rec.get("Page_Start", ""),
                rec.get("Page_End", ""),
            ))

    conn.executemany("""
        INSERT INTO entries (
            serial_no, type,
            author1_last, author1_first,
            author2_last, author2_first,
            author3_last, author3_first,
            author4_last, author4_first,
            editor1_last, editor1_first,
            editor2_last, editor2_first,
            editor3_last, editor3_first,
            title, city, publisher, year, abstract, url,
            book_title, journal, volume, issue, page_start, page_end
        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, rows)

    conn.execute("""
        INSERT INTO entries_fts (rowid, title, abstract, authors, venue)
        SELECT rowid, title, abstract,
            trim(
                coalesce(author1_last,'')  || ' ' || coalesce(author1_first,'') || ' ' ||
                coalesce(author2_last,'')  || ' ' || coalesce(author2_first,'') || ' ' ||
                coalesce(author3_last,'')  || ' ' || coalesce(author3_first,'') || ' ' ||
                coalesce(author4_last,'')  || ' ' || coalesce(author4_first,'') || ' ' ||
                coalesce(editor1_last,'')  || ' ' || coalesce(editor1_first,'') || ' ' ||
                coalesce(editor2_last,'')  || ' ' || coalesce(editor2_first,'') || ' ' ||
                coalesce(editor3_last,'')  || ' ' || coalesce(editor3_first,'')
            ),
            trim(
                coalesce(journal,'')    || ' ' ||
                coalesce(book_title,'') || ' ' ||
                coalesce(publisher,'')
            )
        FROM entries
    """)

    conn.commit()
    return conn


def _entry_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    parts = []
    if d.get("author1_last"):
        name = d["author1_last"]
        if d.get("author1_first"):
            name += f", {d['author1_first']}"
        parts.append(name)
    if d.get("author2_last"):
        parts.append(d["author2_last"])
    if d.get("author3_last"):
        parts.append(d["author3_last"])
    if d.get("author4_last"):
        parts.append(d["author4_last"])
    d["author_display"] = "; ".join(parts) if parts else ""

    abstract = d.get("abstract") or ""
    d["abstract_excerpt"] = abstract[:ABSTRACT_EXCERPT_LEN] + ("…" if len(abstract) > ABSTRACT_EXCERPT_LEN else "")
    return d


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _db
    _db = _build_db()
    yield


app = FastAPI(lifespan=lifespan)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/favicon.ico")
def favicon():
    logo = STATIC_DIR / "nti_logo.png"
    if logo.is_file():
        return FileResponse(logo)
    return JSONResponse(status_code=404, content={"error": "not found"})


@app.get("/api/stats")
def stats():
    row = _db.execute(
        "SELECT COUNT(*) as total, MIN(year) as year_min, MAX(year) as year_max FROM entries WHERE year IS NOT NULL"
    ).fetchone()
    total_all = _db.execute("SELECT COUNT(*) as cnt FROM entries").fetchone()["cnt"]
    return {
        "total": total_all,
        "year_min": row["year_min"],
        "year_max": row["year_max"],
        "last_updated": CORPUS_LAST_UPDATED,
    }


@app.get("/api/health")
def health():
    try:
        n = _db.execute("SELECT COUNT(*) as c FROM entries").fetchone()["c"]
    except Exception:
        n = 0
    return {
        "status": "ok" if n > 0 else "degraded",
        "db_entries": n,
        "corpus_last_updated": CORPUS_LAST_UPDATED,
    }


@app.get("/api/types")
def types():
    rows = _db.execute(
        "SELECT DISTINCT type FROM entries WHERE type != '' ORDER BY type"
    ).fetchall()
    return [r["type"] for r in rows]


# ── Search core ────────────────────────────────────────────────────────────────

def _filter_conditions(year_from, year_to, type_):
    conditions: list[str] = []
    params: list = []
    if year_from is not None:
        conditions.append("e.year >= ?")
        params.append(year_from)
    if year_to is not None:
        conditions.append("e.year <= ?")
        params.append(year_to)
    if type_:
        conditions.append("e.type = ?")
        params.append(type_)
    return conditions, params


def _search_core(fts_match: str, year_from, year_to, type_, page, per_page) -> dict:
    conditions, params = _filter_conditions(year_from, year_to, type_)
    offset = (page - 1) * per_page

    if fts_match:
        where = ("AND " + " AND ".join(conditions)) if conditions else ""
        count_sql = f"SELECT COUNT(*) as cnt FROM entries_fts f JOIN entries e ON e.rowid = f.rowid WHERE entries_fts MATCH ? {where}"
        data_sql = f"SELECT e.*, rank FROM entries_fts f JOIN entries e ON e.rowid = f.rowid WHERE entries_fts MATCH ? {where} ORDER BY rank LIMIT ? OFFSET ?"
        mp = [fts_match] + params
    else:
        where = ("WHERE " + " AND ".join(conditions)) if conditions else ""
        count_sql = f"SELECT COUNT(*) as cnt FROM entries e {where}"
        data_sql = f"SELECT e.* FROM entries e {where} ORDER BY e.year DESC, e.title LIMIT ? OFFSET ?"
        mp = params[:]

    total = _db.execute(count_sql, mp).fetchone()["cnt"]
    rows = _db.execute(data_sql, mp + [per_page, offset]).fetchall()
    return {
        "total": total,
        "page": page,
        "per_page": per_page,
        "results": [_entry_to_dict(r) for r in rows],
    }


def _like_search(q: str, year_from, year_to, type_, page, per_page) -> dict:
    conditions, params = _filter_conditions(year_from, year_to, type_)
    like_q = f"%{q}%"
    conditions.append(
        "(e.title LIKE ? OR e.abstract LIKE ? OR e.journal LIKE ? OR e.book_title LIKE ? OR e.publisher LIKE ?)"
    )
    params += [like_q] * 5
    where = "WHERE " + " AND ".join(conditions)
    offset = (page - 1) * per_page
    total = _db.execute(f"SELECT COUNT(*) as cnt FROM entries e {where}", params).fetchone()["cnt"]
    rows = _db.execute(
        f"SELECT e.* FROM entries e {where} ORDER BY e.year DESC LIMIT ? OFFSET ?",
        params + [per_page, offset],
    ).fetchall()
    return {
        "total": total,
        "page": page,
        "per_page": per_page,
        "results": [_entry_to_dict(r) for r in rows],
    }


def _plain_fts_match(q: str) -> str:
    if not q or not q.strip():
        return ""
    terms = [t.replace('"', '""') for t in q.split() if t.strip()]
    return " ".join(f'"{t}"' for t in terms) if terms else f'"{q.strip()}"'


def _plain_search(q: str, year_from, year_to, type_, page, per_page) -> dict:
    try:
        return _search_core(_plain_fts_match(q), year_from, year_to, type_, page, per_page)
    except sqlite3.OperationalError:
        return _like_search(q or "", year_from, year_to, type_, page, per_page)


@app.get("/api/search")
def search(
    q: str = Query(default=""),
    year_from: Optional[int] = Query(default=None),
    year_to: Optional[int] = Query(default=None),
    type: Optional[str] = Query(default=None),
    page: int = Query(default=1, ge=1),
    per_page: int = Query(default=20, ge=1, le=100),
):
    return _plain_search(q, year_from, year_to, type, page, per_page)


# ── Export ─────────────────────────────────────────────────────────────────────

def _export_entries(ids: list[str]) -> list[dict]:
    ids = [str(i) for i in ids][:1000]
    if not ids:
        return []
    placeholders = ",".join("?" for _ in ids)
    rows = _db.execute(
        f"SELECT * FROM entries WHERE serial_no IN ({placeholders})", ids
    ).fetchall()
    by_id = {str(r["serial_no"]): dict(r) for r in rows}
    return [by_id[i] for i in ids if i in by_id]


def _all_entries() -> list[dict]:
    rows = _db.execute(
        "SELECT * FROM entries ORDER BY year IS NULL, year DESC, title"
    ).fetchall()
    return [dict(r) for r in rows]


def _people(e: dict, kind: str) -> list[tuple[str, str]]:
    n = 4 if kind == "author" else 3
    out = []
    for i in range(1, n + 1):
        last = (e.get(f"{kind}{i}_last") or "").strip()
        first = (e.get(f"{kind}{i}_first") or "").strip()
        if last or first:
            out.append((last, first))
    return out


def _pages(e: dict) -> str:
    s = (e.get("page_start") or "").strip()
    t = (e.get("page_end") or "").strip()
    if s and t:
        return f"{s}–{t}"
    return s or t


_I0, _I1 = "\x01", "\x02"
def _it(s: str) -> str:
    return f"{_I0}{s}{_I1}"
def _strip_markers(s: str) -> str:
    return s.replace(_I0, "").replace(_I1, "")


def _inv(last: str, first: str) -> str:
    return ", ".join(p for p in (last, first) if p)
def _plain_name(last: str, first: str) -> str:
    return " ".join(p for p in (first, last) if p)
def _initials(first: str) -> str:
    return " ".join(f"{p[0]}." for p in re.split(r"[\s\-]+", first) if p)


def _cite_chicago(e: dict) -> str:
    people = _people(e, "author") or _people(e, "editor")
    names = [_inv(*p) if i == 0 else _plain_name(*p) for i, p in enumerate(people)]
    if not names:
        author = ""
    elif len(names) == 1:
        author = names[0]
    elif len(names) == 2:
        author = f"{names[0]} and {names[1]}"
    else:
        author = ", ".join(names[:-1]) + f", and {names[-1]}"
    yr = e.get("year") or "n.d."
    title = (e.get("title") or "").strip().rstrip(".")
    parts = []
    if author:
        parts.append(f"{author}.")
    parts.append(f"{yr}.")
    if e.get("journal"):
        parts.append(f"“{title}.”")
        seg = _it((e["journal"]).strip().rstrip("."))
        if (e.get("volume") or "").strip():
            seg += f" {e['volume'].strip()}"
        if (e.get("issue") or "").strip():
            seg += f", no. {e['issue'].strip()}"
        seg += f" ({yr})"
        if _pages(e):
            seg += f": {_pages(e)}"
        parts.append(seg + ".")
    elif e.get("book_title"):
        parts.append(f"“{title}.”")
        eds = _people(e, "editor")
        inb = f"In {_it(e['book_title'].strip().rstrip('.'))}"
        if eds:
            inb += ", edited by " + ", ".join(_plain_name(*p) for p in eds)
        if _pages(e):
            inb += f", {_pages(e)}"
        parts.append(inb + ".")
        loc = ", ".join(p for p in [(e.get("city") or "").strip(), (e.get("publisher") or "").strip()] if p)
        if loc:
            parts.append(loc + ".")
    else:
        parts.append(f"{_it(title)}.")
        if (e.get("type") or "").strip() == "Thesis":
            pub = (e.get("publisher") or "").strip()
            parts.append(f"PhD diss., {pub}." if pub else "Thesis.")
        else:
            loc = ", ".join(p for p in [(e.get("city") or "").strip(), (e.get("publisher") or "").strip()] if p)
            if loc:
                parts.append(loc + ".")
    url = (e.get("url") or "").strip()
    if url.startswith("http"):
        parts.append(url + ".")
    return " ".join(parts)


def _cite_apa(e: dict) -> str:
    people = _people(e, "author") or _people(e, "editor")
    names = [(_inv(last, _initials(first)) if (last or first) else "") for last, first in people]
    names = [n for n in names if n]
    if not names:
        author = ""
    elif len(names) == 1:
        author = names[0]
    else:
        author = ", ".join(names[:-1]) + f", & {names[-1]}"
    yr = e.get("year") or "n.d."
    title = (e.get("title") or "").strip().rstrip(".")
    parts = []
    if author:
        parts.append(author)
    parts.append(f"({yr}).")
    if e.get("journal"):
        parts.append(f"{title}.")
        seg = _it(e["journal"].strip().rstrip("."))
        if (e.get("volume") or "").strip():
            seg += f", {_it(e['volume'].strip())}"
        if (e.get("issue") or "").strip():
            seg += f"({e['issue'].strip()})"
        if _pages(e):
            seg += f", {_pages(e)}"
        parts.append(seg + ".")
    elif e.get("book_title"):
        parts.append(f"{title}.")
        eds = _people(e, "editor")
        inb = "In "
        if eds:
            inb += ", ".join(f"{_initials(f)} {l}".strip() for l, f in eds) + " (Eds.), "
        inb += _it(e["book_title"].strip().rstrip("."))
        if _pages(e):
            inb += f" (pp. {_pages(e)})"
        parts.append(inb + ".")
        if (e.get("publisher") or "").strip():
            parts.append(e["publisher"].strip() + ".")
    else:
        parts.append(f"{_it(title)}.")
        if (e.get("publisher") or "").strip():
            parts.append(e["publisher"].strip() + ".")
    url = (e.get("url") or "").strip()
    if url.startswith("http"):
        parts.append(url)
    return " ".join(parts)


def _cite_mla(e: dict) -> str:
    people = _people(e, "author") or _people(e, "editor")
    if not people:
        author = ""
    elif len(people) == 1:
        author = _inv(*people[0])
    elif len(people) == 2:
        author = f"{_inv(*people[0])}, and {_plain_name(*people[1])}"
    else:
        author = f"{_inv(*people[0])}, et al"
    yr = e.get("year") or ""
    title = (e.get("title") or "").strip().rstrip(".")
    parts = []
    if author:
        parts.append(f"{author}.")
    if e.get("journal"):
        parts.append(f"“{title}.”")
        seg = _it(e["journal"].strip().rstrip("."))
        if (e.get("volume") or "").strip():
            seg += f", vol. {e['volume'].strip()}"
        if (e.get("issue") or "").strip():
            seg += f", no. {e['issue'].strip()}"
        if yr:
            seg += f", {yr}"
        if _pages(e):
            seg += f", pp. {_pages(e)}"
        parts.append(seg + ".")
    elif e.get("book_title"):
        parts.append(f"“{title}.”")
        seg = _it(e["book_title"].strip().rstrip("."))
        eds = _people(e, "editor")
        if eds:
            seg += ", edited by " + ", ".join(_plain_name(*p) for p in eds)
        if (e.get("publisher") or "").strip():
            seg += f", {e['publisher'].strip()}"
        if yr:
            seg += f", {yr}"
        if _pages(e):
            seg += f", pp. {_pages(e)}"
        parts.append(seg + ".")
    else:
        parts.append(f"{_it(title)}.")
        tail = ", ".join(p for p in [(e.get("publisher") or "").strip(), str(yr) if yr else ""] if p)
        if tail:
            parts.append(tail + ".")
    url = (e.get("url") or "").strip()
    if url.startswith("http"):
        parts.append(url + ".")
    return " ".join(parts)


_CITERS = {"chicago": _cite_chicago, "apa": _cite_apa, "mla": _cite_mla}
_RIS_TYPE = {"Journal Article": "JOUR", "Book": "BOOK", "Book Chapter": "CHAP",
             "Conference Paper": "CPAPER", "Paper": "CPAPER", "Thesis": "THES"}
_BIB_TYPE = {"Journal Article": "article", "Book": "book", "Book Chapter": "incollection",
             "Conference Paper": "inproceedings", "Paper": "inproceedings", "Thesis": "phdthesis"}


def _export_ris(entries: list[dict]) -> str:
    out = []
    for e in entries:
        out.append(f"TY  - {_RIS_TYPE.get((e.get('type') or '').strip(), 'GEN')}")
        for l, f in _people(e, "author"):
            out.append(f"AU  - {_inv(l, f)}")
        for l, f in _people(e, "editor"):
            out.append(f"ED  - {_inv(l, f)}")
        for tag, key in [("TI", "title"), ("PY", "year"), ("JO", "journal"),
                         ("T2", "book_title"), ("VL", "volume"), ("IS", "issue"),
                         ("SP", "page_start"), ("EP", "page_end"),
                         ("PB", "publisher"), ("CY", "city"), ("AB", "abstract")]:
            val = str(e.get(key) or "").strip()
            if val:
                out.append(f"{tag}  - {val}")
        url = (e.get("url") or "").strip()
        if url.startswith("http"):
            out.append(f"UR  - {url}")
        out.append("ER  - ")
        out.append("")
    return "\r\n".join(out)


def _export_bibtex(entries: list[dict]) -> str:
    blocks = []
    for e in entries:
        bt = _BIB_TYPE.get((e.get("type") or "").strip(), "misc")
        people = _people(e, "author") or _people(e, "editor")
        keylast = re.sub(r"[^A-Za-z]", "", people[0][0]) if people and people[0][0] else "ref"
        key = f"{keylast or 'ref'}{e.get('year') or ''}_{(e.get('serial_no') or '').strip()}"
        fields = []
        au = " and ".join(_inv(l, f) for l, f in _people(e, "author"))
        if au:
            fields.append(("author", au))
        ed = " and ".join(_inv(l, f) for l, f in _people(e, "editor"))
        if ed:
            fields.append(("editor", ed))
        for name, k in [("title", "title"), ("year", "year"), ("journal", "journal"),
                        ("booktitle", "book_title"), ("volume", "volume"), ("number", "issue"),
                        ("publisher", "publisher"), ("address", "city")]:
            val = str(e.get(k) or "").strip()
            if val:
                fields.append((name, val))
        if _pages(e):
            fields.append(("pages", _pages(e).replace("–", "--")))
        url = (e.get("url") or "").strip()
        if url.startswith("http"):
            fields.append(("url", url))
        body = ",\n".join(f"  {k} = {{{str(v).replace('{', '').replace('}', '')}}}" for k, v in fields)
        blocks.append(f"@{bt}{{{key},\n{body}\n}}")
    return "\n\n".join(blocks)


_FULL_EXPORT_COLS = [
    ("serial_no", lambda e: e.get("serial_no", "")),
    ("type",      lambda e: e.get("type", "")),
    ("authors",   lambda e: "; ".join(_inv(l, f) for l, f in _people(e, "author"))),
    ("editors",   lambda e: "; ".join(_inv(l, f) for l, f in _people(e, "editor"))),
    ("year",      lambda e: e.get("year") or ""),
    ("title",     lambda e: e.get("title", "")),
    ("journal",   lambda e: e.get("journal", "")),
    ("book_title", lambda e: e.get("book_title", "")),
    ("volume",    lambda e: e.get("volume", "")),
    ("issue",     lambda e: e.get("issue", "")),
    ("pages",     lambda e: _pages(e)),
    ("publisher", lambda e: e.get("publisher", "")),
    ("city",      lambda e: e.get("city", "")),
    ("url",       lambda e: e.get("url", "")),
    ("abstract",  lambda e: e.get("abstract", "")),
]


def _export_csv(entries: list[dict]) -> str:
    import io
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow([h for h, _ in _FULL_EXPORT_COLS])
    for e in entries:
        w.writerow([fn(e) for _, fn in _FULL_EXPORT_COLS])
    return buf.getvalue()


def _export_xlsx(entries: list[dict]) -> bytes:
    import io
    from openpyxl import Workbook
    from openpyxl.styles import Font
    from openpyxl.utils import get_column_letter

    wb = Workbook()
    ws = wb.active
    ws.title = "HB Bibliography"
    ws.append([h for h, _ in _FULL_EXPORT_COLS])
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for e in entries:
        ws.append([fn(e) for _, fn in _FULL_EXPORT_COLS])
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    widths = [9, 14, 26, 22, 6, 50, 24, 24, 7, 7, 10, 22, 16, 40, 80]
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _export_txt(entries: list[dict], style: str) -> str:
    cite = _CITERS.get(style, _cite_chicago)
    return "\r\n\r\n".join(_strip_markers(cite(e)) for e in entries)


def _rtf_escape(s: str) -> str:
    out = []
    for ch in s:
        if ch == "\\":
            out.append("\\\\")
        elif ch == "{":
            out.append("\\{")
        elif ch == "}":
            out.append("\\}")
        elif ch == _I0:
            out.append("{\\i ")
        elif ch == _I1:
            out.append("}")
        elif ord(ch) < 128:
            out.append(ch)
        else:
            code = ord(ch)
            code = code if code <= 0x7FFF else code - 0x10000
            out.append(f"\\u{code}?")
    return "".join(out)


def _export_rtf(entries: list[dict], style: str) -> str:
    cite = _CITERS.get(style, _cite_chicago)
    head = r"{\rtf1\ansi\deff0{\fonttbl{\f0 Times New Roman;}}\fs24 "
    title = ("{\\b Humanistic Buddhism Research Bibliography \\u8212? Selected References}"
             "\\par\\pard\\par ")
    body = " ".join("\\li360\\fi-360 " + _rtf_escape(cite(e)) + "\\par\\pard" for e in entries)
    return head + title + body + "}"


@app.post("/api/export")
def export(req: ExportRequest):
    entries = _export_entries(req.ids)
    if not entries:
        return JSONResponse(status_code=400, content={"error": "No entries selected."})
    fmt = (req.format or "csv").lower()
    style = (req.style or "chicago").lower()

    if fmt == "ris":
        content, media, ext, enc = _export_ris(entries), "application/x-research-info-systems", "ris", "utf-8"
    elif fmt == "bibtex":
        content, media, ext, enc = _export_bibtex(entries), "application/x-bibtex", "bib", "utf-8"
    elif fmt == "csv":
        content, media, ext, enc = _export_csv(entries), "text/csv", "csv", "utf-8-sig"
    elif fmt == "rtf":
        content, media, ext, enc = _export_rtf(entries, style), "application/rtf", "rtf", "ascii"
    elif fmt == "txt":
        content, media, ext, enc = _export_txt(entries, style), "text/plain", "txt", "utf-8"
    else:
        return JSONResponse(status_code=400, content={"error": "Unknown export format."})

    data = content.encode(enc, errors="replace")
    return Response(
        content=data,
        media_type=f"{media}; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="hb-bibliography.{ext}"'},
    )


@app.get("/api/all")
def all_records():
    rows = _db.execute(
        "SELECT * FROM entries ORDER BY year IS NULL, year DESC, title"
    ).fetchall()
    out = []
    for r in rows:
        d = _entry_to_dict(r)
        out.append({
            "sno": d.get("serial_no", ""),
            "type": d.get("type", ""),
            "year": d.get("year") or "",
            "authors": d.get("author_display", ""),
            "editors": "; ".join(_inv(l, f) for l, f in _people(d, "editor")),
            "title": d.get("title", ""),
            "journal": d.get("journal", "") or "",
            "book_title": d.get("book_title", "") or "",
            "volume": d.get("volume", "") or "",
            "issue": d.get("issue", "") or "",
            "pages": _pages(d),
            "publisher": d.get("publisher", "") or "",
            "city": d.get("city", "") or "",
            "venue": d.get("journal") or d.get("book_title") or d.get("publisher") or "",
            "url": d.get("url", "") or "",
            "abstract_excerpt": d.get("abstract_excerpt", "") or "",
            "has_abstract": bool((d.get("abstract") or "").strip()),
        })
    return out


@app.get("/api/entry")
def entry_detail(id: str = Query(default="")):
    row = _db.execute(
        "SELECT * FROM entries WHERE serial_no = ?", (str(id),)
    ).fetchone()
    if not row:
        return JSONResponse(status_code=404, content={"error": "Entry not found."})
    d = _entry_to_dict(row)
    return {
        "sno": d.get("serial_no", ""),
        "type": d.get("type", ""),
        "year": d.get("year") or "",
        "authors": "; ".join(_inv(l, f) for l, f in _people(d, "author")),
        "editors": "; ".join(_inv(l, f) for l, f in _people(d, "editor")),
        "title": d.get("title", ""),
        "journal": d.get("journal", ""),
        "book_title": d.get("book_title", ""),
        "volume": d.get("volume", ""),
        "issue": d.get("issue", ""),
        "pages": _pages(d),
        "publisher": d.get("publisher", ""),
        "city": d.get("city", ""),
        "abstract": d.get("abstract", "") or "",
        "url": d.get("url", "") or "",
    }


@app.get("/api/export-all")
def export_all(format: str = Query(default="csv")):
    entries = _all_entries()
    if not entries:
        return JSONResponse(status_code=503, content={"error": "Corpus unavailable."})
    fmt = (format or "csv").lower()
    if fmt == "csv":
        data = _export_csv(entries).encode("utf-8-sig", errors="replace")
        media, ext = "text/csv; charset=utf-8", "csv"
    elif fmt == "xlsx":
        data = _export_xlsx(entries)
        media = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        ext = "xlsx"
    elif fmt == "ris":
        data = _export_ris(entries).encode("utf-8", errors="replace")
        media, ext = "application/x-research-info-systems; charset=utf-8", "ris"
    elif fmt == "bibtex":
        data = _export_bibtex(entries).encode("utf-8", errors="replace")
        media, ext = "application/x-bibtex; charset=utf-8", "bib"
    else:
        return JSONResponse(status_code=400, content={"error": "Unknown export format."})
    return Response(
        content=data,
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="hb-bibliography-full.{ext}"'},
    )


@app.get("/api/cite")
def cite(id: str = Query(default="")):
    entries = _export_entries([id])
    if not entries:
        return JSONResponse(status_code=404, content={"error": "Entry not found."})
    e = entries[0]
    return {
        "chicago": _strip_markers(_cite_chicago(e)),
        "apa": _strip_markers(_cite_apa(e)),
        "mla": _strip_markers(_cite_mla(e)),
        "ris": _export_ris([e]),
        "bibtex": _export_bibtex([e]),
        "url": (e.get("url") or "").strip(),
    }


def _ga_snippet() -> str:
    ga_id = os.getenv("GA_MEASUREMENT_ID", "").strip()
    if not ga_id:
        return ""
    return (
        f'<!-- Google tag (gtag.js) -->\n'
        f'<script async src="https://www.googletagmanager.com/gtag/js?id={ga_id}"></script>\n'
        f'<script>\n'
        f'  window.dataLayer = window.dataLayer || [];\n'
        f'  function gtag(){{dataLayer.push(arguments);}}\n'
        f"  gtag('js', new Date());\n"
        f"  gtag('config', '{ga_id}');\n"
        f'</script>\n'
    )


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = Path(__file__).parent / "index.html"
    html = html_path.read_text(encoding="utf-8")
    snippet = _ga_snippet()
    if snippet:
        html = html.replace("</head>", snippet + "</head>", 1)
    return HTMLResponse(content=html)
