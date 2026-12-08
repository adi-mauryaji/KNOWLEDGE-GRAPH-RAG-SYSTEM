"""Check a golden set against the stored chunks before trusting any score it produces.

A retrieval run reports a question nobody answered as a miss. It cannot tell a retriever
that failed from an expectation that no chunk could ever satisfy - a phrase with a typo, a
filename that changed, a quotation that PDF extraction broke across a line. Both read as
0.00, and the second kind makes every number in the table lie. This resolves each
expectation against the chunks Postgres holds, using the harness's own `normalise`, so the
two are told apart before the run rather than argued about after it.

    python -m evaluation.validate_golden_set --golden evaluation/golden_set_corpus.json

Exit code 0 when every expectation resolves (controls excepted - a control is declared by
the `control` tag and MUST resolve to nothing), 1 otherwise.
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from db.document_repository import PostgresDocumentRepository
from db.session import create_engine, create_session_factory
from evaluation.golden_set import DEFAULT_PATH, Expectation, GoldenQuestion, GoldenSet, normalise
from utils.config import get_settings

CONTROL_TAG = "control"


def _chunk_matches(expectation: Expectation, filename: str, page: int, text: str) -> bool:
    """Expectation.matches needs a RetrievedChunk; this is the same test over stored rows."""
    if expectation.filename is not None and normalise(expectation.filename) != normalise(filename):
        return False
    if expectation.page is not None and page != expectation.page:
        return False
    return all(normalise(phrase) in text for phrase in expectation.must_contain)


async def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--golden", type=Path, default=DEFAULT_PATH)
    ap.add_argument("--tenant")
    ap.add_argument("--manifest", type=Path, default=Path("evaluation/corpus/manifest.json"),
                    help="checked for control documents a question must not rely on")
    args = ap.parse_args()

    golden = GoldenSet.model_validate_json(args.golden.read_text())
    settings = get_settings()
    tenant = args.tenant or golden.tenant_id or settings.DEFAULT_TENANT_ID

    controls: set[str] = set()
    if args.manifest.exists():
        manifest = json.loads(args.manifest.read_text())
        named = set(manifest.get("must_not_link", {}).get("documents", []))
        controls = {d["filename"] for d in manifest.get("documents", []) if d["id"] in named}

    engine = create_engine(settings.database_url)
    repo = PostgresDocumentRepository(create_session_factory(engine))
    problems: list[str] = []
    try:
        metas = await repo.list_for_tenant(tenant)
        rows: list[tuple[str, int, str]] = []
        for meta in metas:
            for chunk in await repo.list_chunks(meta.doc_id, tenant):
                rows.append((meta.filename, chunk.page_number, normalise(chunk.text)))
        print(f"{args.golden.name}: {len(golden.questions)} questions · "
              f"corpus {len(metas)} documents, {len(rows)} chunks (tenant {tenant})\n")

        for question in golden.questions:
            is_control = CONTROL_TAG in question.tags
            counts = [sum(_chunk_matches(e, f, p, t) for f, p, t in rows)
                      for e in question.relevant]
            spans = question.spans_documents()
            flag = "ctrl" if is_control else ("ok  " if all(counts) else "FAIL")
            print(f"  {flag} {question.id:42} chunks per expectation {counts} · spans {spans}")

            if is_control:
                if any(counts):
                    problems.append(f"{question.id}: a control resolved to {counts} chunks; "
                                    "the matching is too loose")
                continue
            for expectation, n in zip(question.relevant, counts):
                if n == 0:
                    problems.append(f"{question.id}: no chunk satisfies {expectation.describe()}")
            if CONTROL_TAG not in question.tags:
                named = {e.filename for e in question.relevant if e.filename}
                for filename in sorted(named & controls):
                    problems.append(f"{question.id}: relies on control document {filename}, "
                                    "which manifest.json > must_not_link forbids")
    finally:
        await engine.dispose()

    cross = sum(q.spans_documents() > 1 for q in golden.questions)
    print(f"\n{cross} of {len(golden.questions)} questions span 2+ documents")
    if problems:
        print(f"\n{len(problems)} PROBLEMS:")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("every expectation resolves to at least one stored chunk; no control resolves to any")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
