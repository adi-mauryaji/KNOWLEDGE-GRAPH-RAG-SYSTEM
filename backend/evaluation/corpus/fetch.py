"""Download the golden corpus named in manifest.json into pdf/, then verify every file.

The PDFs are not in git (*.pdf is gitignored); this script plus the manifest reproduce them.
Verification is the point: a 200 response is not a usable document. Each file must be a real
PDF, have a page count, and yield extractable text - a scanned opinion with no text layer
would silently ingest as an empty document.

    python fetch.py            # core tier only (20 documents)
    python fetch.py --all      # all 41
    python fetch.py --verify   # re-verify what is on disk, download nothing
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PDF_DIR = HERE / "pdf"
MANIFEST = HERE / "manifest.json"
REPORT = HERE / "fetch_report.json"

# A generic client name on purpose: no user or project identity goes to these servers.
UA = "kg-rag-corpus-builder/1.0 (academic evaluation; non-commercial)"
# arXiv asks automated clients to space bulk requests; other hosts get a shorter pause.
DELAY = {"arxiv": 3.0}
DEFAULT_DELAY = 1.0
MIN_BYTES = 20_000
MIN_TEXT_CHARS = 2_000


def download(url: str, dest: Path) -> tuple[bool, str]:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            body = r.read()
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        return False, f"download failed: {exc}"
    if not body.startswith(b"%PDF"):
        return False, f"not a PDF (starts with {body[:8]!r}, {len(body)} bytes)"
    dest.write_bytes(body)
    return True, ""


def verify(path: Path) -> dict:
    """A file is usable only if it parses as a PDF and gives up enough text to chunk."""
    out: dict = {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    try:
        info = subprocess.run(["pdfinfo", str(path)], capture_output=True, text=True, timeout=60)
        for line in info.stdout.splitlines():
            if line.startswith("Pages:"):
                out["pages"] = int(line.split(":", 1)[1].strip())
            elif line.startswith("Title:"):
                out["pdf_title"] = line.split(":", 1)[1].strip()
    except Exception as exc:
        out["error"] = f"pdfinfo: {exc}"
        return out
    try:
        txt = subprocess.run(["pdftotext", str(path), "-"], capture_output=True, text=True, timeout=180)
        out["text_chars"] = len(txt.stdout.strip())
    except Exception as exc:
        out["error"] = f"pdftotext: {exc}"
        return out
    problems = []
    if out["bytes"] < MIN_BYTES:
        problems.append(f"suspiciously small ({out['bytes']} bytes)")
    if not out.get("pages"):
        problems.append("no page count")
    if out.get("text_chars", 0) < MIN_TEXT_CHARS:
        problems.append(f"little or no extractable text ({out.get('text_chars')} chars) - needs OCR")
    out["ok"] = not problems
    if problems:
        out["problems"] = problems
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="fetch every tier, not just core")
    ap.add_argument("--verify", action="store_true", help="verify files on disk; download nothing")
    args = ap.parse_args()

    manifest = json.loads(MANIFEST.read_text())
    docs = [d for d in manifest["documents"] if args.all or args.verify or d["tier"] == "core"]
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    results, failed = [], []
    for i, doc in enumerate(docs, 1):
        dest = PDF_DIR / doc["filename"]
        row = {"id": doc["id"], "filename": doc["filename"], "cluster": doc["cluster"],
               "tier": doc["tier"], "url": doc["url"], "title": doc["title"]}

        if dest.exists():
            print(f"[{i:2}/{len(docs)}] have     {doc['filename']}")
        elif args.verify:
            row["ok"] = False
            row["problems"] = ["not downloaded"]
            results.append(row)
            failed.append(doc["id"])
            print(f"[{i:2}/{len(docs)}] MISSING  {doc['filename']}")
            continue
        else:
            print(f"[{i:2}/{len(docs)}] get      {doc['filename']} ... ", end="", flush=True)
            ok, err = download(doc["url"], dest)
            if not ok:
                row["ok"] = False
                row["problems"] = [err]
                results.append(row)
                failed.append(doc["id"])
                print(f"FAILED: {err}")
                continue
            print(f"{dest.stat().st_size // 1024} KiB")
            time.sleep(DELAY.get(doc["source"], DEFAULT_DELAY))

        row.update(verify(dest))
        results.append(row)
        if not row.get("ok"):
            failed.append(doc["id"])
            print(f"          ^ PROBLEM: {'; '.join(row.get('problems', [row.get('error', '?')]))}")

    usable = [r for r in results if r.get("ok")]
    REPORT.write_text(json.dumps({"documents": results,
                                  "usable": len(usable),
                                  "failed": failed,
                                  "total_pages": sum(r.get("pages", 0) for r in usable),
                                  "total_text_chars": sum(r.get("text_chars", 0) for r in usable)},
                                 indent=2) + "\n")
    print(f"\nusable {len(usable)}/{len(results)} · "
          f"{sum(r.get('pages', 0) for r in usable)} pages · "
          f"{sum(r.get('text_chars', 0) for r in usable):,} chars · report: {REPORT.name}")
    if failed:
        print("failed/unusable: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
