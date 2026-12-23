#!/usr/bin/env python3
"""Verify every entry in references.bib against live bibliographic APIs.

Checks:
1. Non-blank title, 4-digit year, and non-blank venue (journal/booktitle), with
   zero "Submitted to" or placeholder venues.
2. Exact normalized title and exact year against Crossref (for DOI entries),
   arXiv (for eprint entries), and Semantic Scholar / PMLR / NeurIPS / arXiv
   journal_ref/comment / OpenReview when conference year > preprint year.
3. Author surname overlap against the matched API record.
4. Regenerates verification_report.md and checks that the report count matches
   the references.bib entry count cleanly.

Exits 0 iff every entry passes all checks and the report count matches.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

USER_AGENT = "PaperOrchestraBibVerifier/1.0 (mailto:paperorchestra@adaptiveweights.org)"
ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

PLACEHOLDER_PATTERNS = (
    "submitted to",
    "under review",
    "to appear",
    "forthcoming",
    "placeholder",
    "unpublished",
)


def normalize_title(text: str) -> str:
    """Normalize a title for exact word-for-word comparison."""
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", "", text)
    text = text.replace("{", "").replace("}", "")
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def normalize_ascii(text: str) -> str:
    """Strip LaTeX accents/braces and fold Unicode to lowercase ASCII."""
    text = html.unescape(text)
    # Handle common BibTeX accent macros like {\"o} before stripping braces
    text = re.sub(r'\\["\'`^~=.uvHcdbrt]\s*\{?([A-Za-z])\}?', r"\1", text)
    text = text.replace("{", "").replace("}", "")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return text.lower().strip()


def extract_bib_surnames(author_field: str) -> tuple[list[str], bool]:
    """Extract normalized surnames from BibTeX author field and whether 'and others' is used."""
    if not author_field.strip():
        return [], False
    parts = [p.strip() for p in re.split(r"\s+and\s+", author_field.strip()) if p.strip()]
    has_others = False
    surnames: list[str] = []
    for part in parts:
        if part.lower() == "others":
            has_others = True
            continue
        if "," in part:
            surname_raw = part.split(",", 1)[0]
        else:
            tokens = part.split()
            surname_raw = tokens[-1] if tokens else ""
        norm = re.sub(r"[^a-z0-9-]", "", normalize_ascii(surname_raw))
        if norm:
            surnames.append(norm)
    return surnames, has_others


def extract_api_author_blobs(api_authors: list[str]) -> list[str]:
    """Normalize API author names into searchable ASCII surname/token blobs."""
    blobs: list[str] = []
    for a in api_authors:
        norm = re.sub(r"[^a-z0-9\s-]", " ", normalize_ascii(a))
        norm = re.sub(r"\s+", " ", norm).strip()
        if norm:
            blobs.append(norm)
    return blobs


def check_author_overlap(
    bib_author: str, api_authors: list[str]
) -> tuple[bool, str]:
    """Verify BibTeX author surnames overlap cleanly with the matched API authors."""
    bib_surnames, has_others = extract_bib_surnames(bib_author)
    if not bib_surnames:
        return False, "missing BibTeX author"
    api_blobs = extract_api_author_blobs(api_authors)
    if not api_blobs:
        return False, "API returned no authors"

    # First author surname must appear in the first two API authors (allows leading team name)
    first_surname = bib_surnames[0]
    first_window = " | ".join(api_blobs[:2])
    if not re.search(rf"(?<![a-z0-9]){re.escape(first_surname)}(?![a-z0-9])", first_window):
        return False, f"first-author mismatch ({first_surname!r} not in {api_blobs[:2]!r})"

    all_api_text = " | ".join(api_blobs)
    matched = sum(
        1
        for s in bib_surnames
        if re.search(rf"(?<![a-z0-9]){re.escape(s)}(?![a-z0-9])", all_api_text)
    )
    ratio = matched / len(bib_surnames)
    min_ratio = 1.0 if has_others else 0.9
    if ratio < min_ratio:
        missing = [
            s
            for s in bib_surnames
            if not re.search(rf"(?<![a-z0-9]){re.escape(s)}(?![a-z0-9])", all_api_text)
        ]
        return False, f"author surname overlap {matched}/{len(bib_surnames)} (missing: {missing[:5]})"
    return True, f"{matched}/{len(bib_surnames)}"


def http_get(url: str, timeout: int = 25, retries: int = 4, base_delay: float = 2.0) -> bytes:
    """Fetch URL with polite retries and exponential backoff on 429/5xx/timeouts."""
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504):
                retry_after = exc.headers.get("Retry-After")
                wait = float(retry_after) if retry_after and retry_after.isdigit() else base_delay * (2**attempt)
                time.sleep(wait)
            else:
                raise
        except (urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
            time.sleep(base_delay * (2**attempt))
    assert last_err is not None
    raise last_err


def parse_bib(bib_path: Path) -> list[dict]:
    """Parse a BibTeX file into a list of {key, type, cluster, fields} dicts."""
    raw = bib_path.read_text(encoding="utf-8")
    entries: list[dict] = []
    i = 0
    n = len(raw)
    current_cluster = "Uncategorized"

    while i < n:
        at_idx = raw.find("@", i)
        segment = raw[i : at_idx if at_idx != -1 else n]
        for line in segment.splitlines():
            cm = re.match(r"^\s*%\s*(Cluster\s+\d+:\s*.+?)\s*$", line)
            if cm:
                current_cluster = cm.group(1).strip()
        if at_idx == -1:
            break
        m = re.match(r"@([A-Za-z]+)\s*\{\s*([^,\s]+)\s*,", raw[at_idx:])
        if not m:
            i = at_idx + 1
            continue
        entry_type = m.group(1).lower()
        key = m.group(2).strip()
        pos = at_idx + m.end()
        depth = 1
        start_body = pos
        while pos < n and depth > 0:
            ch = raw[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        body = raw[start_body : pos - 1]
        fields = _parse_fields(body)
        entries.append({"key": key, "type": entry_type, "cluster": current_cluster, "fields": fields})
        i = pos

    return entries


def _parse_fields(body: str) -> dict[str, str]:
    """Parse key = {value} pairs inside a BibTeX entry body."""
    fields: dict[str, str] = {}
    i = 0
    n = len(body)
    while i < n:
        while i < n and body[i] in " \t\r\n,":
            i += 1
        if i >= n:
            break
        m = re.match(r"([A-Za-z0-9_-]+)\s*=\s*", body[i:])
        if not m:
            break
        fname = m.group(1).lower()
        i += m.end()
        if i >= n:
            break
        if body[i] == "{":
            i += 1
            depth = 1
            start = i
            while i < n and depth > 0:
                if body[i] == "{":
                    depth += 1
                elif body[i] == "}":
                    depth -= 1
                i += 1
            val = body[start : i - 1]
        elif body[i] == '"':
            i += 1
            start = i
            while i < n and body[i] != '"':
                if body[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                i += 1
            val = body[start:i]
            i += 1
        else:
            start = i
            while i < n and body[i] not in ",\r\n":
                i += 1
            val = body[start:i].strip()
        fields[fname] = re.sub(r"\s+", " ", val).strip()
    return fields


def validate_bib_fields(entry: dict) -> str | None:
    """Validate required fields and reject blank or placeholder venues/years."""
    key = entry["key"]
    etype = entry["type"]
    fields = entry["fields"]

    title = fields.get("title", "").strip()
    year = fields.get("year", "").strip()
    if not title:
        return f"{key}: blank title"
    if not re.fullmatch(r"\d{4}", year):
        return f"{key}: blank or invalid year ({year!r})"

    if etype == "article":
        venue = fields.get("journal", "").strip()
    elif etype in ("inproceedings", "incollection", "proceedings"):
        venue = fields.get("booktitle", "").strip()
    else:
        venue = (fields.get("journal") or fields.get("booktitle") or fields.get("publisher") or "").strip()

    if not venue:
        return f"{key}: blank venue field for @{etype}"

    for fname in ("journal", "booktitle", "note", "venue", "howpublished"):
        val = fields.get(fname, "").lower()
        for pat in PLACEHOLDER_PATTERNS:
            if pat in val:
                return f"{key}: placeholder phrase {pat!r} in {fname}={fields[fname]!r}"
    return None


def fetch_arxiv_batch(arxiv_ids: list[str]) -> dict[str, dict]:
    """Fetch metadata for all arXiv IDs in one batch query."""
    if not arxiv_ids:
        return {}
    url = f"https://export.arxiv.org/api/query?id_list={','.join(arxiv_ids)}&max_results={max(50, len(arxiv_ids) + 5)}"
    xml_bytes = http_get(url, timeout=35, retries=4, base_delay=4.0)
    root = ET.fromstring(xml_bytes)
    out: dict[str, dict] = {}
    for entry in root.findall("atom:entry", ARXIV_NS):
        id_el = entry.find("atom:id", ARXIV_NS)
        title_el = entry.find("atom:title", ARXIV_NS)
        pub_el = entry.find("atom:published", ARXIV_NS)
        if id_el is None or title_el is None or pub_el is None:
            continue
        raw_id = id_el.text.strip().split("/abs/")[-1]
        base_id = raw_id.split("v")[0]
        title = " ".join((title_el.text or "").split())
        if not title or title == "Error":
            continue
        authors = [a.find("atom:name", ARXIV_NS).text.strip() for a in entry.findall("atom:author", ARXIV_NS)]
        jref_el = entry.find("arxiv:journal_ref", ARXIV_NS)
        cmt_el = entry.find("arxiv:comment", ARXIV_NS)
        out[base_id] = {
            "title": title,
            "year": pub_el.text.strip()[:4],
            "authors": authors,
            "journal_ref": " ".join(jref_el.text.split()) if jref_el is not None and jref_el.text else "",
            "comment": " ".join(cmt_el.text.split()) if cmt_el is not None and cmt_el.text else "",
        }
    return out


def fetch_crossref_doi(doi: str) -> dict:
    """Fetch a work's metadata from Crossref by DOI."""
    url = f"https://api.crossref.org/works/{urllib.parse.quote(doi)}"
    data = json.loads(http_get(url, timeout=25, retries=4, base_delay=1.5))["message"]
    titles = data.get("title") or [""]
    date_parts = (data.get("issued") or {}).get("date-parts") or [[None]]
    year = str(date_parts[0][0]) if date_parts and date_parts[0] and date_parts[0][0] else ""
    venue = (data.get("container-title") or [""])[0]
    authors = [
        f"{a.get('family', '')}, {a.get('given', '')}".strip(", ")
        for a in (data.get("author") or [])
        if a.get("family") or a.get("name")
    ]
    return {
        "title": " ".join(titles[0].split()),
        "year": year,
        "venue": venue,
        "authors": authors,
        "doi": data.get("DOI", doi),
    }


def fetch_s2_arxiv(arxiv_id: str) -> dict | None:
    """Try Semantic Scholar API for arXiv paper (returns None on 429/404)."""
    url = f"https://api.semanticscholar.org/graph/v1/paper/ARXIV:{urllib.parse.quote(arxiv_id)}?fields=title,year,venue,authors"
    try:
        data = json.loads(http_get(url, timeout=15, retries=1, base_delay=1.5))
        if data and data.get("title"):
            authors = [a.get("name", "") for a in (data.get("authors") or []) if a.get("name")]
            return {
                "title": data["title"],
                "year": str(data.get("year", "")),
                "venue": data.get("venue", ""),
                "authors": authors,
            }
    except Exception:
        return None
    return None


def verify_meta_tags_url(url: str, label: str, expected_title: str, expected_year: str) -> tuple[bool, str, list[str]]:
    """Verify title, publication year, and authors via citation_* HTML meta tags (PMLR/NeurIPS)."""
    raw_html = http_get(url, timeout=20, retries=3, base_delay=1.0).decode("utf-8", errors="ignore")
    t_m = re.search(r'<meta\s+name="citation_title"\s+content="([^"]+)"', raw_html)
    d_m = re.search(r'<meta\s+name="citation_publication_date"\s+content="([^"]+)"', raw_html)
    authors = re.findall(r'<meta\s+name="citation_author"\s+content="([^"]+)"', raw_html)
    if not t_m or not d_m:
        return False, f"Missing {label} citation meta tags", []
    page_title = t_m.group(1)
    page_year = d_m.group(1)[:4]
    if normalize_title(page_title) != normalize_title(expected_title):
        return False, f"{label} title mismatch: {page_title!r}", []
    if page_year != expected_year:
        return False, f"{label} year mismatch: {page_year} != {expected_year}", []
    return True, f"{label} ({page_year})", authors


def verify_openreview(title: str, expected_year: str) -> tuple[bool, str, list[str]]:
    """Verify accepted conference/TMLR publication on OpenReview search API (never Submitted/Withdrawn)."""
    encoded = urllib.parse.quote(title)
    endpoints = [
        f"https://api2.openreview.net/notes/search?term={encoded}&limit=10",
        f"https://api.openreview.net/notes/search?term={encoded}&limit=10",
    ]
    norm_target = normalize_title(title)
    for ep in endpoints:
        try:
            notes = json.loads(http_get(ep, timeout=20, retries=3, base_delay=1.5)).get("notes", [])
        except Exception:
            continue
        for note in notes:
            content = note.get("content", {})
            nt = content.get("title", {}).get("value") if isinstance(content.get("title"), dict) else content.get("title")
            nv = content.get("venue", {}).get("value") if isinstance(content.get("venue"), dict) else content.get("venue")
            na = content.get("authors", {}).get("value") if isinstance(content.get("authors"), dict) else content.get("authors")
            if not nt or not nv:
                continue
            nv_str = str(nv)
            nv_low = nv_str.lower()
            if any(bad in nv_low for bad in ("corr", "submitted to", "withdrawn", "rejected", "desk reject")):
                continue
            if normalize_title(nt) != norm_target:
                continue
            year_ok = expected_year in nv_str
            if not year_ok and "tmlr" in nv_low and "accepted" in nv_low:
                ts_ms = note.get("pdate") or note.get("cdate")
                if isinstance(ts_ms, (int, float)) and time.gmtime(ts_ms / 1000).tm_year == int(expected_year):
                    year_ok = True
            if year_ok:
                authors = [str(a) for a in na] if isinstance(na, list) else []
                return True, f"OpenReview ({nv_str})", authors
    return False, f"No accepted OpenReview venue for year {expected_year}", []


def verify_entry(entry: dict, arxiv_cache: dict[str, dict]) -> dict:
    """Verify a single BibTeX entry; returns structured result dict."""
    key = entry["key"]
    fields = entry["fields"]
    bib_title = fields.get("title", "")
    bib_year = fields.get("year", "")
    bib_author = fields.get("author", "")
    doi = fields.get("doi", "")
    eprint = fields.get("eprint", "")
    url = fields.get("url", "")

    field_err = validate_bib_fields(entry)
    if field_err:
        return {"ok": False, "source": field_err, "author_status": "FAIL", "api_source": "-", "identifier": "-"}

    if doi:
        cr = fetch_crossref_doi(doi)
        if normalize_title(cr["title"]) != normalize_title(bib_title):
            return {
                "ok": False,
                "source": f"{key}: Crossref title mismatch ({cr['title']!r} != {bib_title!r})",
                "author_status": "FAIL",
                "api_source": "Crossref",
                "identifier": f"`{doi}`",
            }
        if cr["year"] != bib_year:
            return {
                "ok": False,
                "source": f"{key}: Crossref year mismatch ({cr['year']} != {bib_year})",
                "author_status": "FAIL",
                "api_source": "Crossref",
                "identifier": f"`{doi}`",
            }
        a_ok, a_msg = check_author_overlap(bib_author, cr["authors"])
        if not a_ok:
            return {
                "ok": False,
                "source": f"{key}: Crossref {a_msg}",
                "author_status": "FAIL",
                "api_source": "Crossref",
                "identifier": f"`{doi}`",
            }
        time.sleep(0.25)
        api_label = "Crossref (+ arXiv)" if eprint else "Crossref"
        ident = f"`{doi}` / `{eprint}`" if eprint else f"`{doi}`"
        return {
            "ok": True,
            "source": f"Crossref DOI:{doi} ({cr['year']}) | authors {a_msg}",
            "author_status": a_msg,
            "api_source": api_label,
            "identifier": ident,
        }

    if eprint:
        ax = arxiv_cache.get(eprint)
        if not ax:
            return {
                "ok": False,
                "source": f"{key}: arXiv ID {eprint} not found",
                "author_status": "FAIL",
                "api_source": "arXiv",
                "identifier": f"`{eprint}`",
            }
        if normalize_title(ax["title"]) != normalize_title(bib_title):
            return {
                "ok": False,
                "source": f"{key}: arXiv title mismatch ({ax['title']!r} != {bib_title!r})",
                "author_status": "FAIL",
                "api_source": "arXiv",
                "identifier": f"`{eprint}`",
            }
        a_ok, a_msg = check_author_overlap(bib_author, ax["authors"])
        if not a_ok:
            return {
                "ok": False,
                "source": f"{key}: arXiv {a_msg}",
                "author_status": "FAIL",
                "api_source": "arXiv",
                "identifier": f"`{eprint}`",
            }

        if "proceedings.mlr.press" in url:
            ok, msg, pmlr_authors = verify_meta_tags_url(url, "PMLR", bib_title, bib_year)
            if ok:
                if pmlr_authors:
                    p_ok, p_msg = check_author_overlap(bib_author, pmlr_authors)
                    if not p_ok:
                        return {
                            "ok": False,
                            "source": f"{key}: PMLR {p_msg}",
                            "author_status": "FAIL",
                            "api_source": "arXiv + PMLR",
                            "identifier": f"`{eprint}`",
                        }
                return {
                    "ok": True,
                    "source": f"arXiv:{eprint} + {msg} | authors {a_msg}",
                    "author_status": a_msg,
                    "api_source": f"arXiv + {msg}",
                    "identifier": f"`{eprint}`",
                }
            return {
                "ok": False,
                "source": f"{key}: {msg}",
                "author_status": "FAIL",
                "api_source": "arXiv + PMLR",
                "identifier": f"`{eprint}`",
            }

        if "proceedings.neurips.cc" in url:
            ok, msg, nips_authors = verify_meta_tags_url(url, "NeurIPS", bib_title, bib_year)
            if ok:
                if nips_authors:
                    n_ok, n_msg = check_author_overlap(bib_author, nips_authors)
                    if not n_ok:
                        return {
                            "ok": False,
                            "source": f"{key}: NeurIPS {n_msg}",
                            "author_status": "FAIL",
                            "api_source": "arXiv + NeurIPS",
                            "identifier": f"`{eprint}`",
                        }
                return {
                    "ok": True,
                    "source": f"arXiv:{eprint} + {msg} | authors {a_msg}",
                    "author_status": a_msg,
                    "api_source": f"arXiv + {msg}",
                    "identifier": f"`{eprint}`",
                }
            return {
                "ok": False,
                "source": f"{key}: {msg}",
                "author_status": "FAIL",
                "api_source": "arXiv + NeurIPS",
                "identifier": f"`{eprint}`",
            }

        if ax["year"] == bib_year:
            return {
                "ok": True,
                "source": f"arXiv:{eprint} ({ax['year']}) | authors {a_msg}",
                "author_status": a_msg,
                "api_source": "arXiv",
                "identifier": f"`{eprint}`",
            }

        cmt_blob = f"{ax['journal_ref']} {ax['comment']}"
        venue_match = re.search(
            rf"\b(ICLR|ICML|NeurIPS|ACL|EMNLP|COLM|TMLR|Transactions on Machine Learning Research)\b[^\d]{{0,20}}{re.escape(bib_year)}\b",
            cmt_blob,
            re.IGNORECASE,
        )
        if venue_match:
            return {
                "ok": True,
                "source": f"arXiv:{eprint} + arXiv comment/jref ({venue_match.group(1)} {bib_year}) | authors {a_msg}",
                "author_status": a_msg,
                "api_source": f"arXiv + arXiv comment ({venue_match.group(1)} {bib_year})",
                "identifier": f"`{eprint}`",
            }

        s2 = fetch_s2_arxiv(eprint)
        if s2 and normalize_title(s2["title"]) == normalize_title(bib_title) and s2["year"] == bib_year:
            if s2["authors"]:
                s2_ok, s2_msg = check_author_overlap(bib_author, s2["authors"])
                if not s2_ok:
                    return {
                        "ok": False,
                        "source": f"{key}: SemanticScholar {s2_msg}",
                        "author_status": "FAIL",
                        "api_source": "arXiv + SemanticScholar",
                        "identifier": f"`{eprint}`",
                    }
            return {
                "ok": True,
                "source": f"arXiv:{eprint} + SemanticScholar ({s2['year']}) | authors {a_msg}",
                "author_status": a_msg,
                "api_source": f"arXiv + SemanticScholar ({s2['year']})",
                "identifier": f"`{eprint}`",
            }

        ok, msg, or_authors = verify_openreview(bib_title.replace("{", "").replace("}", ""), bib_year)
        if ok:
            if or_authors:
                or_ok, or_msg = check_author_overlap(bib_author, or_authors)
                if not or_ok:
                    return {
                        "ok": False,
                        "source": f"{key}: OpenReview {or_msg}",
                        "author_status": "FAIL",
                        "api_source": "arXiv + OpenReview",
                        "identifier": f"`{eprint}`",
                    }
            return {
                "ok": True,
                "source": f"arXiv:{eprint} + {msg} | authors {a_msg}",
                "author_status": a_msg,
                "api_source": f"arXiv + {msg}",
                "identifier": f"`{eprint}`",
            }

        return {
            "ok": False,
            "source": f"{key}: year {bib_year} != arXiv published {ax['year']} and unconfirmed by secondary API ({msg})",
            "author_status": "FAIL",
            "api_source": "arXiv",
            "identifier": f"`{eprint}`",
        }

    return {
        "ok": False,
        "source": f"{key}: no doi or eprint identifier to verify",
        "author_status": "FAIL",
        "api_source": "-",
        "identifier": "-",
    }


def render_report(entries: list[dict], results: list[dict], bib_name: str) -> str:
    """Render the Markdown verification report."""
    total = len(entries)
    verified = sum(1 for r in results if r["ok"])
    lines = [
        "# Literature Verification Report",
        "",
        "- **Target Paper:** *Target-Weight-Free Cross-Family Verification: Untrained Baselines, Conditional Shift, and Limits of Mid-Depth Localization*",
        f"- **Total Verified Entries:** {verified} / {total}",
        "- **Verification Script:** `verify_bib.py` (exit code `0`; title, year, venue, and author surname checks)",
        f"- **BibTeX File:** `{bib_name}`",
        "",
        "## Verified Entries",
        "",
        "| # | BibTeX Key | Cluster | Exact Verified Title | Year | Author Overlap | API Source | arXiv ID / DOI |",
        "|---:|---|---|---|---:|---:|---|---|",
    ]
    for idx, (entry, res) in enumerate(zip(entries, results), start=1):
        title_clean = entry["fields"].get("title", "").replace("{", "").replace("}", "").replace("|", "\\|")
        year = entry["fields"].get("year", "")
        cluster = entry.get("cluster", "Uncategorized").replace("|", "\\|")
        lines.append(
            f"| {idx} | `{entry['key']}` | {cluster} | {title_clean} | {year} | {res['author_status']} | {res['api_source']} | {res['identifier']} |"
        )
    lines.append("")
    return "\n".join(lines)


def verify_report_parity(report_path: Path, expected_count: int) -> tuple[bool, str]:
    """Verify the generated report matches expected_count and has no 'Submitted to' placeholders."""
    text = report_path.read_text(encoding="utf-8")
    if "submitted to" in text.lower():
        return False, "Report contains forbidden 'Submitted to' venue string"
    m = re.search(r"\*\*Total Verified Entries:\*\*\s*(\d+)\s*/\s*(\d+)", text)
    if not m:
        return False, "Missing Total Verified Entries header in report"
    rep_verified, rep_total = int(m.group(1)), int(m.group(2))
    row_count = sum(1 for line in text.splitlines() if re.match(r"^\|\s*\d+\s*\|", line))
    if rep_verified != expected_count or rep_total != expected_count or row_count != expected_count:
        return (
            False,
            f"Report count mismatch: header={rep_verified}/{rep_total}, rows={row_count}, bib={expected_count}",
        )
    return True, f"Report parity OK ({expected_count}/{expected_count} rows)"


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify references.bib against live bibliographic APIs.")
    parser.add_argument(
        "bib_file",
        nargs="?",
        default=str(Path(__file__).resolve().parent / "references.bib"),
        help="Path to references.bib",
    )
    parser.add_argument(
        "--report",
        default="",
        help="Path to verification_report.md (defaults to sibling verification_report.md when verifying references.bib)",
    )
    parser.add_argument(
        "--no-report",
        action="store_true",
        help="Skip regenerating verification_report.md",
    )
    args = parser.parse_args()
    bib_path = Path(args.bib_file).resolve()
    entries = parse_bib(bib_path)
    if not entries:
        print(f"ERROR: No BibTeX entries parsed from {bib_path}", file=sys.stderr)
        return 1

    arxiv_ids = sorted({e["fields"]["eprint"] for e in entries if e["fields"].get("eprint") and not e["fields"].get("doi")})
    arxiv_cache = fetch_arxiv_batch(arxiv_ids)

    results: list[dict] = []
    failures: list[str] = []
    for idx, entry in enumerate(entries, start=1):
        try:
            res = verify_entry(entry, arxiv_cache)
        except Exception as exc:
            res = {
                "ok": False,
                "source": f"{entry['key']}: exception {exc}",
                "author_status": "FAIL",
                "api_source": "-",
                "identifier": "-",
            }
        results.append(res)
        status = "PASS" if res["ok"] else "FAIL"
        print(f"[{idx:02d}/{len(entries):02d}] {status} | {entry['key']} | {res['source']}")
        if not res["ok"]:
            failures.append(res["source"])

    print(f"\nSummary: {len(entries) - len(failures)}/{len(entries)} verified.")
    if failures:
        print("Failures:", file=sys.stderr)
        for fail in failures:
            print(f"  - {fail}", file=sys.stderr)
        return 1

    if not args.no_report:
        report_path = Path(args.report).resolve() if args.report else bib_path.parent / "verification_report.md"
        report_path.write_text(render_report(entries, results, bib_path.name), encoding="utf-8")
        parity_ok, parity_msg = verify_report_parity(report_path, len(entries))
        print(f"Report: {report_path} ({parity_msg})")
        if not parity_ok:
            print(f"ERROR: {parity_msg}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
