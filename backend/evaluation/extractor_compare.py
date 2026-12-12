"""The gate on local extraction: GLiNER against the LLM on the SAME chunks (ADR-042).

The ROADMAP's condition for approving local CPU extraction was "a quality comparison against
Gemini on ~25 chunks". This is that comparison, and its thresholds are fixed here, in the
file, BEFORE the run - the same discipline as `evaluation.graph_diagnostics`.

Neither side is ground truth. The LLM's list is what the graph USED to be built from, so the
question is not "which is right" but "does the local model recover what the paid one found,
without flooding the graph with noise" - plus two things an LLM could never promise and a
local model must: the same answer twice, and a corpus-sized run that finishes in hours.

    python -m evaluation.extractor_compare --n 25 [--provider both] [--json out.json]

Costs: the `gliner` arm is Rs 0 and offline. The `llm` arm spends ONE Gemini call per chunk
out of the free tier's 500 a day (ADR-028), so --n 25 costs 25 of them.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

from bootstrap import build_services
from evaluation.graph_diagnostics import loose_key
from graph.entity_extractor import EntityExtractor
from graph.gliner_extractor import GLiNERExtractor
from graph.neo4j_graph_store import entity_key
from ingestion.reference_filter import looks_like_reference_list
from models.document import Chunk
from models.graph import Entity, ExtractionResult
from utils.config import get_settings

# --- the gate, fixed before the measurement -------------------------------------------
G_RECALL = 0.60        # share of the LLM's entities GLiNER also finds (loose key)
G_DENSITY_LOW = 0.5    # GLiNER entities per chunk, as a multiple of the LLM's
G_DENSITY_HIGH = 3.0
G_NONEMPTY = 0.95      # chunks where the local extractor returns at least one entity
G_SECONDS_PER_CHUNK = 2.0   # 4024 chunks in ~2.2 h, i.e. one sitting and not six days


def sample_chunks(documents: list[tuple[str, str, list[Chunk]]], n: int,
                  seed: int, markers: int) -> list[tuple[str, Chunk]]:
    """`n` prose chunks spread across the corpus, deterministically.

    Round-robin over documents by filename so the 11 court opinions and the 33 papers are
    both represented, and inside a document a seeded random pick. Reference-list chunks are
    excluded because the pipeline excludes them (`EXTRACTION_SKIP_REFERENCES`), so measuring
    them would measure something that never reaches either extractor.
    """
    rng = random.Random(seed)
    pools = []
    for _doc_id, filename, chunks in sorted(documents, key=lambda d: d[1]):
        prose = [c for c in chunks if not looks_like_reference_list(c.text, markers)]
        rng.shuffle(prose)
        pools.append((filename, prose))
    picked: list[tuple[str, Chunk]] = []
    while len(picked) < n and any(pool for _, pool in pools):
        for filename, pool in pools:
            if pool and len(picked) < n:
                picked.append((filename, pool.pop()))
    return picked


async def load_corpus(settings, tenant: str) -> list[tuple[str, str, list[Chunk]]]:
    services = build_services(settings)
    try:
        repository = services.ingestion.repository
        out = []
        for meta in await repository.list_for_tenant(tenant):
            chunks = await repository.list_chunks(meta.doc_id, tenant)
            out.append((meta.doc_id, meta.filename, chunks))
        return out
    finally:
        await services.engine.dispose()


def run_extractor(extractor, chunks: list[tuple[str, Chunk]], label: str,
                  quiet: bool) -> list[tuple[ExtractionResult, float]]:
    results = []
    for i, (filename, chunk) in enumerate(chunks, 1):
        started = time.perf_counter()
        result = extractor.extract(chunk.text, chunk.chunk_id)
        elapsed = time.perf_counter() - started
        results.append((result, elapsed))
        if not quiet:
            print(f"  [{label}] {i}/{len(chunks)} {filename[:40]:40s} "
                  f"{len(result.entities):3d} entities {elapsed:6.2f}s"
                  f"{' ERROR: ' + result.error if result.error else ''}", flush=True)
    return results


# "L. Barrault" out of a PDF reaches one extractor as "Loic Barrault" and the other as
# "Lo c Barrault" (the ligature trap of ADR-012), and a bibliography name arrives as
# "Calomino, A." on one side and "A. Calomino" on the other. Those are the same entity by
# any reading, and the graph keys them differently - so the strict and loose numbers below
# are the ones the gate is judged on, and this third one is a DIAGNOSTIC that says how much
# of a disagreement is really a spelling difference.
_ETAL = re.compile(r"\bet\s+al\b")


def aligned_key(name: str) -> str:
    return " ".join(sorted(loose_key(_ETAL.sub(" ", name)).split()))


KEYS = {"strict": entity_key, "loose": loose_key, "aligned": aligned_key}


def keys(result: ExtractionResult, how: str) -> set[str]:
    return {KEYS[how](e.name) for e in result.entities}


def summarise(results: list[tuple[ExtractionResult, float]]) -> dict:
    counts = [len(r.entities) for r, _ in results]
    times = [t for _, t in results]
    types: dict[str, int] = {}
    for r, _ in results:
        for e in r.entities:
            types[e.type] = types.get(e.type, 0) + 1
    return {
        "chunks": len(results),
        "entities_total": sum(counts),
        "entities_per_chunk_mean": round(statistics.fmean(counts), 2) if counts else 0.0,
        "entities_per_chunk_median": statistics.median(counts) if counts else 0,
        "entities_per_chunk_max": max(counts, default=0),
        "chunks_with_no_entity": sum(1 for c in counts if c == 0),
        "errors": sum(1 for r, _ in results if r.error),
        "seconds_per_chunk_mean": round(statistics.fmean(times), 3) if times else 0.0,
        "seconds_per_chunk_median": round(statistics.median(times), 3) if times else 0.0,
        "seconds_per_chunk_max": round(max(times, default=0.0), 3),
        "types": dict(sorted(types.items(), key=lambda kv: -kv[1])),
        "model": results[0][0].extraction_model if results else "none",
    }


def agree(a: list[tuple[ExtractionResult, float]], b: list[tuple[ExtractionResult, float]],
          chunks: list[tuple[str, Chunk]], how: str) -> dict:
    """How much of each side the other found, micro-averaged over chunks, plus the misses.

    Micro-averaged (one ratio over summed sets) and not a mean of per-chunk ratios, so a
    chunk with two entities cannot weigh as much as one with twenty.
    """
    inter = union = only_a = only_b = 0
    examples = []
    for (ra, _), (rb, _), (filename, chunk) in zip(a, b, chunks):
        ka, kb = keys(ra, how), keys(rb, how)
        inter += len(ka & kb)
        union += len(ka | kb)
        only_a += len(ka - kb)
        only_b += len(kb - ka)
        examples.append({
            "filename": filename, "chunk_id": chunk.chunk_id,
            "shared": sorted(ka & kb),
            "gliner_only": sorted(ka - kb),
            "llm_only": sorted(kb - ka),
        })
    return {
        "key": how,
        "jaccard": round(inter / union, 3) if union else 0.0,
        "gliner_recovers_of_llm": round(inter / (inter + only_b), 3) if inter + only_b else 0.0,
        "llm_recovers_of_gliner": round(inter / (inter + only_a), 3) if inter + only_a else 0.0,
        "shared": inter, "gliner_only": only_a, "llm_only": only_b,
        "per_chunk": examples,
    }


def replay_llm_arm(path: Path, chunks: list[tuple[str, Chunk]]
                   ) -> list[tuple[ExtractionResult, float]]:
    """The LLM arm of an earlier run, read back instead of paid for again.

    A knob sweep on the local extractor compares against a FIXED reference this way, which
    is both cheaper and sounder: re-asking the LLM would move both sides of the comparison
    at once. Refuses a file that does not hold this exact sample.
    """
    saved = json.loads(path.read_text()).get("entities", {}).get("llm", {})
    missing = [c.chunk_id for _f, c in chunks if c.chunk_id not in saved]
    if missing:
        raise SystemExit(f"{path} has no LLM entities for {len(missing)} of the sampled "
                         f"chunks (first: {missing[0]}); re-run with the same --n and --seed")
    return [(ExtractionResult(chunk_id=c.chunk_id, extraction_model="replay",
                              entities=[Entity(name=e[0], type=e[1]) for e in saved[c.chunk_id]]),
             0.0) for _f, c in chunks]


def determinism(extractor, chunks: list[tuple[str, Chunk]], k: int) -> dict:
    """The same chunk twice: identical entity sets, or the claim of determinism is false."""
    same = 0
    for _filename, chunk in chunks[:k]:
        first = keys(extractor.extract(chunk.text, chunk.chunk_id), "strict")
        second = keys(extractor.extract(chunk.text, chunk.chunk_id), "strict")
        same += first == second
    return {"chunks_checked": min(k, len(chunks)), "identical": same}


def verdict(gliner: dict, llm: dict | None, overlap: dict | None, repeat: dict,
            corpus_chunks: int) -> list[tuple[str, bool, str]]:
    rows: list[tuple[str, bool, str]] = []
    nonempty = (gliner["chunks"] - gliner["chunks_with_no_entity"]) / max(1, gliner["chunks"])
    rows.append((f"G3 chunks with >=1 entity >= {G_NONEMPTY:.0%}", nonempty >= G_NONEMPTY,
                 f"{nonempty:.0%} ({gliner['errors']} errors)"))
    hours = gliner["seconds_per_chunk_mean"] * corpus_chunks / 3600
    rows.append((f"G4 <= {G_SECONDS_PER_CHUNK}s a chunk",
                 gliner["seconds_per_chunk_mean"] <= G_SECONDS_PER_CHUNK,
                 f"{gliner['seconds_per_chunk_mean']}s -> {hours:.1f} h for {corpus_chunks} chunks"))
    rows.append(("G5 same chunk twice, same entities",
                 repeat["identical"] == repeat["chunks_checked"],
                 f"{repeat['identical']}/{repeat['chunks_checked']}"))
    if llm and overlap:
        rows.append((f"G1 recovers >= {G_RECALL:.0%} of the LLM's entities",
                     overlap["gliner_recovers_of_llm"] >= G_RECALL,
                     f"{overlap['gliner_recovers_of_llm']:.0%} "
                     f"(shared {overlap['shared']}, LLM-only {overlap['llm_only']})"))
        ratio = (gliner["entities_per_chunk_mean"] / llm["entities_per_chunk_mean"]
                 if llm["entities_per_chunk_mean"] else 0.0)
        rows.append((f"G2 density {G_DENSITY_LOW}-{G_DENSITY_HIGH}x the LLM's",
                     G_DENSITY_LOW <= ratio <= G_DENSITY_HIGH,
                     f"{ratio:.2f}x ({gliner['entities_per_chunk_mean']} vs "
                     f"{llm['entities_per_chunk_mean']} a chunk)"))
    return rows


async def compare(args) -> int:
    settings = get_settings()
    tenant = args.tenant or settings.DEFAULT_TENANT_ID
    documents = await load_corpus(settings, tenant)
    corpus_chunks = sum(len(c) for _, _, c in documents)
    if not documents:
        print(f"no documents for tenant {tenant!r}", file=sys.stderr)
        return 2
    chunks = sample_chunks(documents, args.n, args.seed, settings.EXTRACTION_REFERENCE_MARKERS)
    print(f"{len(documents)} documents, {corpus_chunks} chunks ingested; "
          f"sampling {len(chunks)} prose chunks (seed {args.seed})")

    local = GLiNERExtractor(threshold=args.threshold,
                            max_entities=args.max_entities,
                            labels=LABEL_SETS[args.labels])
    load_started = time.perf_counter()
    local.warm()
    load_seconds = time.perf_counter() - load_started
    print(f"GLiNER {local.model_name} loaded in {load_seconds:.1f}s "
          f"(labels: {args.labels}, threshold {local.threshold}, "
          f"max {local.max_entities} entities a chunk)")

    gliner_results = run_extractor(local, chunks, "gliner", args.quiet)
    repeat = determinism(local, chunks, args.determinism)

    llm_results = None
    if args.replay:
        llm_results = replay_llm_arm(args.replay, chunks)
        print(f"LLM arm replayed from {args.replay}: 0 Gemini calls")
    elif args.provider == "both":
        print(f"LLM arm: {len(chunks)} Gemini calls out of the free tier's 500 a day")
        llm_results = run_extractor(EntityExtractor(), chunks, "llm", args.quiet)

    gliner_summary = summarise(gliner_results)
    llm_summary = summarise(llm_results) if llm_results else None
    overlaps = {how: agree(gliner_results, llm_results, chunks, how) for how in KEYS
                } if llm_results else {}
    overlap = overlaps.get("loose")

    rows = verdict(gliner_summary, llm_summary, overlap, repeat, corpus_chunks)
    print("\n--- gate ---")
    for name, ok, detail in rows:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:46s} {detail}")
    passed = all(ok for _, ok, _ in rows)
    print(f"\nverdict: {'PASS' if passed else 'FAIL'} "
          f"({sum(ok for _, ok, _ in rows)}/{len(rows)} thresholds)")

    if args.json:
        payload = {
            "tenant": tenant, "sample": args.n, "seed": args.seed,
            "labels": args.labels, "threshold": local.threshold,
            "max_entities": local.max_entities, "model_load_seconds": round(load_seconds, 1),
            "corpus_chunks": corpus_chunks,
            "gliner": gliner_summary, "llm": llm_summary,
            "determinism": repeat,
            "overlap_strict": overlaps.get("strict"),
            "overlap_loose": overlaps.get("loose"),
            "overlap_aligned": overlaps.get("aligned"),
            # The raw lists, so a later run can replay this LLM arm instead of paying for
            # it again (--replay): a knob sweep on the local side then costs nothing.
            "entities": {
                "gliner": {c.chunk_id: [[e.name, e.type, e.confidence] for e in r.entities]
                           for (_f, c), (r, _t) in zip(chunks, gliner_results)},
                "llm": {c.chunk_id: [[e.name, e.type] for e in r.entities]
                        for (_f, c), (r, _t) in zip(chunks, llm_results)} if llm_results else {},
            },
            "gate": [{"check": n, "pass": ok, "detail": d} for n, ok, d in rows],
            "passed": passed,
            "sampled_chunks": [{"filename": f, "chunk_id": c.chunk_id,
                                "words": len(c.text.split())} for f, c in chunks],
        }
        Path(args.json).write_text(json.dumps(payload, indent=2))
        print(f"wrote {args.json}")
    return 0 if passed else 1


# Label phrasing is the whole prompt for a zero-shot model, so it is a measurable knob
# and not a detail. "plain" is what the LLM extractor's prompt names; "descriptive"
# spells the same five types out for a model that has never seen this project.
LABEL_SETS = {
    "plain": {"person": "Person", "organization": "Organization", "technology": "Technology",
              "concept": "Concept", "location": "Location"},
    "descriptive": {"person": "Person",
                    "organization or institution": "Organization",
                    "software, model, algorithm or system": "Technology",
                    "method, technique or theory": "Concept",
                    "place or jurisdiction": "Location"},
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=25, help="chunks to sample (default 25)")
    ap.add_argument("--seed", type=int, default=42, help="sampling seed (default 42)")
    ap.add_argument("--provider", choices=("both", "gliner"), default="both",
                    help="both: also run the LLM arm and spend --n Gemini calls")
    ap.add_argument("--labels", choices=tuple(LABEL_SETS), default="plain")
    ap.add_argument("--threshold", type=float, default=None, help="GLiNER score floor")
    ap.add_argument("--max-entities", type=int, default=None,
                    help="cap on entities a chunk, 0 = none")
    ap.add_argument("--replay", type=Path, default=None,
                    help="reuse the LLM arm from an earlier run's JSON (same --n and --seed)")
    ap.add_argument("--determinism", type=int, default=3,
                    help="chunks to extract twice as a determinism check (default 3)")
    ap.add_argument("--tenant", default=None)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--quiet", action="store_true", help="no per-chunk lines")
    args = ap.parse_args(argv)
    return asyncio.run(compare(args))


if __name__ == "__main__":
    raise SystemExit(main())
