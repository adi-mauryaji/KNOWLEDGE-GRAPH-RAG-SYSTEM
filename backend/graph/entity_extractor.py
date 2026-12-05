import json
import re
import threading
import time
from openai import OpenAI, RateLimitError
from models.graph import Entity, Relationship, ExtractionResult
from utils.config import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)
settings = get_settings()

EXTRACTION_SYSTEM_PROMPT = """You are an expert knowledge graph extractor for technical and research documents.

Your task is to extract named entities and their relationships from the provided text.

ENTITY TYPES (use exactly these):
- Person: Individual people (researchers, authors, scientists)
- Organization: Companies, universities, research labs, institutes
- Technology: Software, algorithms, frameworks, models, tools
- Concept: Abstract ideas, techniques, theories, methods
- Location: Places, countries, cities

RELATIONSHIP TYPES (use exactly these):
- USES: Entity uses/employs another entity
- CREATED_BY: Entity was created by another entity
- DEPENDS_ON: Entity depends on another entity technically
- RELATED_TO: General semantic relationship
- PART_OF: Entity is a component of another
- AUTHORED_BY: Document authored by person
- AFFILIATED_WITH: Person/tech affiliated with organization
- INTRODUCED: Entity introduced a concept/technology

RULES:
1. Only extract entities clearly mentioned in the text
2. Relationships must be explicitly or strongly implied in the text
3. Entity names should be in their canonical form (e.g., "BERT" not "bert")
4. Minimum 2 entities needed to create a relationship
5. Return ONLY valid JSON — no preamble, no markdown
"""

EXTRACTION_USER_TEMPLATE = """Extract entities and relationships from this text:

{text}

Return ONLY this JSON structure:
{{
  "entities": [
    {{"name": "EntityName", "type": "Person|Organization|Technology|Concept|Location"}}
  ],
  "relationships": [
    {{"source": "Entity1", "target": "Entity2", "type": "RELATIONSHIP_TYPE"}}
  ]
}}"""

# Google answers a 429 with the wait it wants, in the body and sometimes in a header
_RETRY_DELAY_PATTERNS = (
    re.compile(r"retryDelay['\"]?\s*:\s*['\"]?(\d+(?:\.\d+)?)s"),
    re.compile(r"retry in (\d+(?:\.\d+)?)s"),
)


class RateLimiter:
    """Spaces LLM calls to stay under a requests-per-minute ceiling; rpm <= 0 disables it.

    Shared by every extraction thread of a document, because the quota is per API key,
    not per thread. A 429 that slips through still pushes the whole schedule back.
    """

    def __init__(self, rpm: int):
        self._interval = 60.0 / rpm if rpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next_slot = 0.0

    def acquire(self) -> None:
        """Claim the next slot, then sleep until it (outside the lock, so callers don't queue)"""
        if self._interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            wait = max(0.0, self._next_slot - now)
            self._next_slot = max(now, self._next_slot) + self._interval
        if wait > 0:
            time.sleep(wait)

    def penalise(self, seconds: float) -> None:
        """Hold every slot back by at least `seconds`, after a limit we did not predict"""
        with self._lock:
            self._next_slot = max(self._next_slot, time.monotonic() + seconds)


VALID_ENTITY_TYPES = {"Person", "Organization", "Technology", "Concept", "Location"}
VALID_REL_TYPES = {
    "USES", "CREATED_BY", "DEPENDS_ON", "RELATED_TO",
    "PART_OF", "AUTHORED_BY", "AFFILIATED_WITH", "INTRODUCED"
}

class EntityExtractor:

    def __init__(self, rpm: int | None = None, retries: int | None = None,
                 retry_max_wait: float | None = None):
        self.limiter = RateLimiter(settings.EXTRACTION_RPM if rpm is None else rpm)
        self.retries = settings.EXTRACTION_RETRIES if retries is None else retries
        self.retry_max_wait = (settings.EXTRACTION_RETRY_MAX_WAIT
                               if retry_max_wait is None else retry_max_wait)

        if settings.LLM_PROVIDER == "gemini":
            self.client = OpenAI(
                api_key=settings.GEMINI_API_KEY,
                base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            )
            self.model = settings.GEMINI_CHAT_MODEL
        else:
            self.client = OpenAI(api_key=settings.OPENAI_API_KEY, base_url=settings.OPENAI_BASE_URL)
            self.model = settings.EXTRACTION_MODEL
            
        #self.client = OpenAI(api_key=settings.OPENAI_API_KEY)
        #self.model = settings.EXTRACTION_MODEL

    def extract(self, text: str, chunk_id: str) -> ExtractionResult:
        text = text[:3000]   # Save tokens, focus extraction

        try:
            raw_result = self._call_llm_with_retry(text)
            return self._validate_and_clean(raw_result, chunk_id)
        except json.JSONDecodeError as e:
            logger.warning(f"JSON parse failed for chunk {chunk_id}: {e}")
            return ExtractionResult(entities=[], relationships=[], chunk_id=chunk_id, error=f"bad JSON: {e}")
        except Exception as e:
            logger.error(f"Extraction failed for chunk {chunk_id}: {e}")
            return ExtractionResult(entities=[], relationships=[], chunk_id=chunk_id, error=str(e))

    def _call_llm_with_retry(self, text: str) -> dict:
        """Rate-limited call that retries a 429 for as long as EXTRACTION_RETRIES allows.

        Without this a chunk that meets the free-tier ceiling reaches the graph with no
        entities at all, and nothing retries it later.
        """
        attempts = max(1, self.retries + 1)
        for attempt in range(1, attempts + 1):
            self.limiter.acquire()
            try:
                return self._call_llm(text)
            except RateLimitError as e:
                if attempt == attempts:
                    raise
                delay = self._retry_after(e, attempt)
                self.limiter.penalise(delay)
                logger.warning(
                    f"Rate limited by {self.model} on attempt {attempt}/{attempts}; "
                    f"waiting {delay:.1f}s"
                )
                time.sleep(delay)
        raise AssertionError("unreachable: the loop returns or raises")

    def _retry_after(self, error: RateLimitError, attempt: int) -> float:
        """Seconds to wait: what the server asked for, else exponential backoff; capped"""
        header = getattr(getattr(error, "response", None), "headers", None)
        candidates: list[float] = []
        if header is not None:
            raw = header.get("retry-after")
            if raw:
                try:
                    candidates.append(float(raw))
                except (TypeError, ValueError):
                    pass
        text = str(error)
        for pattern in _RETRY_DELAY_PATTERNS:
            found = pattern.search(text)
            if found:
                candidates.append(float(found.group(1)))
        wait = max(candidates) if candidates else 2.0 * 2 ** attempt
        return min(max(wait, 0.0), self.retry_max_wait)

    def _call_llm(self, text: str) -> dict:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": EXTRACTION_USER_TEMPLATE.format(text=text)}
            ],
            response_format={"type": "json_object"},
            temperature=0.0,
            max_tokens=settings.EXTRACTION_MAX_TOKENS
        )
        choice = response.choices[0]
        if choice.finish_reason == "length":
            logger.warning(
                f"Extraction output hit EXTRACTION_MAX_TOKENS={settings.EXTRACTION_MAX_TOKENS} "
                f"on model {self.model}; the JSON is probably cut off"
            )
        return json.loads(choice.message.content)

    def _validate_and_clean(self, raw: dict, chunk_id: str) -> ExtractionResult:
        """Validate LLM output — never trust it blindly"""
        entities = []
        for e in raw.get("entities", []):
            if not isinstance(e, dict):
                continue
            if "name" not in e or "type" not in e:
                continue
            if e["type"] not in VALID_ENTITY_TYPES:
                logger.debug(f"Invalid entity type: {e['type']}, skipping")
                continue
            if len(e["name"]) < 2 or len(e["name"]) > 100:
                continue
            entities.append(Entity(name=e["name"].strip(), type=e["type"]))

        entity_names = {e.name for e in entities}

        relationships = []
        for r in raw.get("relationships", []):
            if not isinstance(r, dict):
                continue
            if not all(k in r for k in ["source", "target", "type"]):
                continue
            if r["type"] not in VALID_REL_TYPES:
                logger.debug(f"Invalid rel type: {r['type']}, skipping")
                continue
            if r["source"] not in entity_names or r["target"] not in entity_names:
                continue
            if r["source"] == r["target"]:
                continue
            relationships.append(Relationship(source=r["source"], target=r["target"], type=r["type"]))

        return ExtractionResult(entities=entities, relationships=relationships, chunk_id=chunk_id)