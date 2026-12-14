import json
import os
from collections.abc import Iterator

import httpx

API_BASE = os.getenv("BACKEND_API_URL", "http://localhost:8000/api/v1")
# Which tenant this UI is. Empty is correct for the single-user demo: the backend then
# answers as DEFAULT_TENANT_ID. Once the backend runs with AUTH_REQUIRED=true, a key is
# the only way in, and `python manage_keys.py create <tenant>` prints one.
API_KEY = os.getenv("BACKEND_API_KEY", "").strip()


def explain(error: Exception) -> str:
    """The sentence to put in front of the user for a failed call.

    `raise_for_status` gives "Client error '409 Conflict' for url ..." and a link
    to an HTTP reference, which tells the reader nothing about their file. The
    backend already writes the useful sentence into `detail` - a duplicate upload,
    for instance, names the existing doc_id and says to delete it first - so that
    is what gets shown when it is there.
    """
    if isinstance(error, httpx.HTTPStatusError):
        try:
            detail = error.response.json().get("detail")
        except ValueError:
            detail = None
        if detail:
            return str(detail)
        return f"the API answered {error.response.status_code}"
    if isinstance(error, httpx.RequestError):
        return f"could not reach the API at {error.request.url}"
    return str(error)


class APIClient:
    def __init__(self):
        self.base = API_BASE
        # Sent on every call. /health is deliberately not tenant-scoped (the container's
        # health check has no key), so a wrong key shows up on the first real request.
        self.headers = {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}


    def upload_document(self, file_bytes: bytes, filename: str) -> dict:
        with httpx.Client(timeout = 120) as client:
            response = client.post(
                f"{self.base}/upload",
                files = {"file": (filename, file_bytes, "application/pdf")},
                headers = self.headers,
            )
            response.raise_for_status()
            return response.json()

    def chat_stream(self, query: str, doc_ids: list[str] | None = None,
                    top_k: int = 5) -> Iterator[tuple[str, dict]]:
        """`POST /chat/stream` as `(event, payload)` pairs (ADR-045).

        The endpoint was built in ADR-045 and until now nothing called it: the UI
        used `chat()` and sat on a spinner for the whole answer, which on this stack
        is around eight seconds. The events arrive in the order the facts become true -
        `sources` before the first token, then `delta` per piece, then `done` with the
        whole answer and the citation check.

        Parsing is deliberately minimal rather than a full SSE implementation: this
        server sends one `event:` line and one `data:` line per frame, and inventing
        support for multi-line `data:` or comments would be code no response exercises.
        An `error` frame is a normal frame - once the first byte is out the status is
        200 forever, so failures arrive in the body, not in the status code.
        """
        body = {"query": query, "doc_ids": doc_ids, "top_k": top_k}
        with httpx.Client(timeout = 120) as client:
            with client.stream("POST", f"{self.base}/chat/stream", json = body,
                               headers = self.headers) as response:
                response.raise_for_status()
                event = "message"
                for line in response.iter_lines():
                    if line.startswith("event: "):
                        event = line[len("event: "):]
                    elif line.startswith("data: "):
                        yield event, json.loads(line[len("data: "):])

    def get_documents(self) -> list:
        with httpx.Client(timeout=30) as client:
            response = client.get(f"{self.base}/documents", headers=self.headers)
            response.raise_for_status()
            return response.json()

    def document_status(self, doc_id: str) -> dict:
        """`GET /document/{id}`: the per-stage ingestion record behind one document.

        The list endpoint carries a single `status` for the whole document, so a
        failure there says only that something went wrong. This says which of the
        five stages it was, with the error the stage recorded and the attempt count
        of the job that ran it.
        """
        with httpx.Client(timeout=30) as client:
            response = client.get(f"{self.base}/document/{doc_id}", headers=self.headers)
            response.raise_for_status()
            return response.json()

    def delete_document(self, doc_id: str) -> dict:
        """`DELETE /document/{id}`: remove it from Postgres, Qdrant and Neo4j.

        The backend refuses a re-upload of bytes it already holds and tells the
        caller to delete the document first (ADR-044). Until this existed the UI
        gave that instruction and no way to follow it.
        """
        with httpx.Client(timeout=60) as client:
            response = client.delete(f"{self.base}/document/{doc_id}", headers=self.headers)
            response.raise_for_status()
            return response.json()

    def get_graph(self, doc_id: str | None = None, entity_type: str | None = None,
                  limit: int = 100) -> dict:
        """`GET /graph`. `entity_type` and `limit` are the endpoint's own parameters;
        the UI pinned them at "any" and 100 and never offered either."""
        params: dict[str, str | int] = {"limit": limit}
        if doc_id:
            params["doc_id"] = doc_id
        if entity_type:
            params["entity_type"] = entity_type
        with httpx.Client(timeout=30) as client:
            response = client.get(f"{self.base}/graph", params=params, headers=self.headers)
            response.raise_for_status()
            return response.json()

    def health_check(self) -> bool:
        try:
            with httpx.Client(timeout=5) as client:
                response = client.get(f"{self.base.replace('/api/v1', '')}/health",
                                      headers=self.headers)
                return response.status_code == 200
        except httpx.RequestError:
            return False
