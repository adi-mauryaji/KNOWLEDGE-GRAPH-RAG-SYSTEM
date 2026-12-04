"""Contract tests for the BlobStore port, run against every adapter (local folder today)."""
import pytest

from storage.local_blob_store import LocalBlobStore


@pytest.fixture(params=["local"])
def store(request, tmp_path):
    return LocalBlobStore(str(tmp_path / "blobs"))


async def test_put_then_read_through_a_local_copy(store):
    await store.put("t1/d1.pdf", b"%PDF-1")
    async with store.local_copy("t1/d1.pdf") as path:
        assert path.read_bytes() == b"%PDF-1"


async def test_put_overwrites(store):
    await store.put("t1/d1.pdf", b"old")
    await store.put("t1/d1.pdf", b"new")
    async with store.local_copy("t1/d1.pdf") as path:
        assert path.read_bytes() == b"new"


async def test_delete_removes_and_can_repeat(store):
    await store.put("t1/d1.pdf", b"x")
    await store.delete("t1/d1.pdf")
    await store.delete("t1/d1.pdf")
    with pytest.raises(FileNotFoundError):
        async with store.local_copy("t1/d1.pdf"):
            pass


@pytest.mark.parametrize("key", ["../escape.pdf", "t1/../../escape.pdf", "/etc/passwd", "", "."])
async def test_keys_outside_the_store_are_rejected(store, key):
    with pytest.raises(ValueError):
        await store.put(key, b"x")
    with pytest.raises(ValueError):
        await store.delete(key)


async def test_local_put_leaves_no_partial_file(tmp_path):
    store = LocalBlobStore(str(tmp_path))
    await store.put("t1/d1.pdf", b"x")
    assert sorted(p.name for p in (tmp_path / "t1").iterdir()) == ["d1.pdf"]
