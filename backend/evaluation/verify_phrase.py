"""Is this phrase a sound `must_contain` for a golden-set expectation?

ADR-031 found two expectations that no number could have flagged. `x09`'s phrase is a SECTION
HEADING that lands 930 characters into a 1399-character chunk whose first two thirds describe a
different objective; `x05`'s lives in the reporter's SYLLABUS rather than the Opinion of the
Court. Both matched, both were satisfied by a passage that is not where the document answers
the question, and `Expectation.must_contain` cannot see the difference because it matches
anywhere in a chunk.

So before a phrase goes into a golden set, ask the corpus about it:

- **how many chunks match.** One is ideal. Several are fine when they say the same thing, which
  is what makes the set's choice between them arbitrary (`x08`) - but you have to look.
- **where in the chunk it sits.** A phrase in the last fifth is usually a heading or a boundary
  artefact: the chunk is mostly about whatever came before it.
- **what surrounds it.** The only check that catches a syllabus, an abstract, a related-work
  paragraph or a bibliography entry, and no rule can replace reading it.

    python -m evaluation.verify_phrase bert.pdf "task #2: next sentence prediction"
    python -m evaluation.verify_phrase chinchilla.pdf "scaled in equal proportions" --window 400

Reads Postgres only: no retrieval, no embedding, no LLM call, Rs 0.
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bootstrap import build_services                             # noqa: E402
from core.text_match import normalise                            # noqa: E402
from utils.config import get_settings                            # noqa: E402

# A phrase this far into a chunk is probably a heading or a boundary artefact. It is a hint and
# NOT the check: calibrated against the defect that motivated this tool, it would have missed
# it. `x09`'s heading sits 66% in, below any threshold worth setting, and what gives it away is
# the text BEFORE it being about a different objective. So the position is printed for every
# hit, the surrounding text always, and the reading is the verdict.
TAIL = 0.80


async def look(filename: str, phrase: str, window: int) -> list[dict]:
    settings = get_settings()
    services = build_services(settings)
    repo = services.ingestion.repository
    tenant = settings.DEFAULT_TENANT_ID
    wanted = normalise(phrase)

    documents = [d for d in await repo.list_for_tenant(tenant)
                 if normalise(d.filename) == normalise(filename)]
    if not documents:
        names = sorted(normalise(d.filename) for d in await repo.list_for_tenant(tenant))
        raise SystemExit(f"no document named {filename}. Known: {', '.join(names[:8])} ...")

    hits = []
    for document in documents:
        for chunk in await repo.list_chunks(document.doc_id, tenant):
            text = " ".join(chunk.text.split())
            at = normalise(text).find(wanted)
            if at < 0:
                continue
            hits.append({
                "chunk_id": chunk.chunk_id,
                "page": chunk.page_number,
                "chars": len(text),
                "at": at,
                "share": at / len(text) if text else 0.0,
                "context": text[max(0, at - window // 2): at + window],
            })
    await services.engine.dispose()
    return hits


def report(filename: str, phrase: str, hits: list[dict]) -> int:
    if not hits:
        print(f"\nNO CHUNK of {filename} contains \"{phrase}\".")
        print("An expectation on it can never match: retrieval would be blamed for the phrasing.")
        return 1

    print(f"\n\"{phrase}\" in {filename}: {len(hits)} chunk(s)\n")
    for hit in sorted(hits, key=lambda h: h["share"]):
        flag = "  <-- NEAR THE END: heading or boundary? read it" if hit["share"] >= TAIL else ""
        print(f"  p.{hit['page']} {hit['chunk_id'][:8]} · at {hit['at']} of {hit['chars']} "
              f"chars ({hit['share']:.0%} in){flag}")
        print(f"     ...{hit['context']}...\n")

    if len(hits) > 1:
        print(f"{len(hits)} chunks match, so a `cited` figure will depend on WHICH one the answer "
              f"credits (ADR-030/031). Fine if they say the same thing - read them and decide.")
    # A court opinion repeats its holding three times over: the reporter's syllabus on the
    # first pages, the Opinion of the Court, and often a dissent restating it to disagree.
    # ADR-031's `x05` named the syllabus; a dissent would be worse, since it states the
    # opposite of what the case held. Mechanical hint only - the page number is all this knows.
    early = [h for h in hits if h["page"] <= 2]
    if early and len(hits) > 1:
        print(f"{len(early)} hit(s) on page 1-2. In a court opinion that is usually the "
              f"reporter's SYLLABUS, not the Court's reasoning (ADR-031's `x05`), and a later "
              f"hit may be a DISSENT stating the opposite. Name the passage you mean.")
    late = [h for h in hits if h["share"] >= TAIL]
    if late:
        print(f"{len(late)} of them hold the phrase in the last {100 - int(TAIL * 100)}% of the "
              f"chunk, which is where a section heading lands.")
    print("Read the surrounding text before accepting the phrase: position alone does not "
          "settle it. The defect this tool exists for (`x09`, ADR-031) sits 66% in, which no "
          "threshold would flag - what gave it away was the two thirds BEFORE it describing a "
          "different objective.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("filename")
    ap.add_argument("phrase")
    ap.add_argument("--window", type=int, default=260, help="characters of surrounding text")
    args = ap.parse_args()
    return report(args.filename, args.phrase,
                  asyncio.run(look(args.filename, args.phrase, args.window)))


if __name__ == "__main__":
    raise SystemExit(main())
