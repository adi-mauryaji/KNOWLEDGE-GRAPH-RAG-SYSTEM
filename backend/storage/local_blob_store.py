"""BlobStore on a local folder (local-free profile). Keys are relative paths
inside the root; anything that would land outside it is rejected."""
import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path


class LocalBlobStore:

    def __init__(self, root: str):
        self.root = Path(root).resolve()

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if path == self.root or not path.is_relative_to(self.root):
            raise ValueError(f"invalid blob key: {key!r}")
        return path

    async def put(self, key: str, data: bytes) -> None:
        path = self._path(key)

        def write() -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.name + ".part")
            partial.write_bytes(data)
            partial.replace(path)  # readers never see half a file

        await asyncio.to_thread(write)

    @asynccontextmanager
    async def local_copy(self, key: str) -> AsyncGenerator[Path, None]:
        path = self._path(key)
        if not path.is_file():
            raise FileNotFoundError(f"blob not found: {key}")
        yield path

    async def delete(self, key: str) -> None:
        """Deleting a missing blob is not an error, so a retried delete succeeds"""
        await asyncio.to_thread(self._path(key).unlink, missing_ok=True)
