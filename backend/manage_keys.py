"""API keys from the shell: `python manage_keys.py --help` from backend/.

An operator tool, not an endpoint. A /admin/keys route would need a key to call it, and
there is no key to call it with before the first one exists; and the one credential that
can mint credentials for every tenant belongs behind shell access, not behind HTTP.

It builds one adapter rather than calling bootstrap.build_services: the composition root
also loads the embedding model and opens Qdrant and Neo4j, none of which a key needs.
"""
import argparse
import asyncio
import re
import sys

from core.api_keys import ApiKeyInfo
from core.ports import ApiKeyStore
from db.api_key_store import PostgresApiKeyStore
from db.session import check_schema, create_engine, create_session_factory
from utils.config import get_settings


# A tenant id is a folder name in the blob store, a property on every Neo4j node and the
# scope of every query - and it is typed here by hand, once, after which every document
# filed under a typo is invisible to the tenant without it. LocalBlobStore already refuses
# a key that would leave its root, so this is hygiene, not the barrier: it is here so that
# `Acme` and `acme` cannot quietly become two tenants.
TENANT_ID = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")


def tenant_id(value: str) -> str:
    if not TENANT_ID.fullmatch(value):
        raise argparse.ArgumentTypeError(
            f"{value!r}: a tenant id is 1-64 characters of a-z, 0-9, - and _, "
            "starting with a letter or a digit")
    return value


def _format(keys: list[ApiKeyInfo]) -> str:
    if not keys:
        return "no keys"
    rows = [("PREFIX", "TENANT", "CREATED", "STATE", "LABEL")] + [
        (k.prefix, k.tenant_id, k.created_at.strftime("%Y-%m-%d %H:%M"),
         "active" if k.active else "revoked", k.label) for k in keys]
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip()
                     for row in rows)


async def run(args: argparse.Namespace, store: ApiKeyStore) -> int:
    """The commands themselves, against any ApiKeyStore. Returns the process exit code."""
    if args.command == "create":
        key = await store.create(args.tenant, args.label)
        print(f"tenant: {args.tenant}\nkey:    {key}\n\n"
              "This is the only time the key is shown: only its hash is stored. "
              "Send it as `Authorization: Bearer <key>`.")
        return 0

    if args.command == "list":
        print(_format(await store.list_keys(args.tenant)))
        return 0

    if args.command == "revoke":
        if await store.revoke(args.prefix):
            print(f"revoked {args.prefix}")
            return 0
        print(f"no active key with prefix {args.prefix}", file=sys.stderr)
        return 1

    raise AssertionError(f"unreachable: {args.command}")  # argparse rejects anything else


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)

    create = commands.add_parser("create", help="mint a key for a tenant and print it once")
    create.add_argument("tenant", type=tenant_id, help="tenant id, e.g. acme: lower-case "
                        "letters, digits, - and _ (this is the scope of everything it owns)")
    create.add_argument("--label", default="", help="who or what this key is for")

    listing = commands.add_parser("list", help="every key, revoked ones included")
    listing.add_argument("--tenant", type=tenant_id, default=None,
                         help="only this tenant's keys")

    revoke = commands.add_parser("revoke", help="stop a key working, by its prefix")
    revoke.add_argument("prefix", help="the PREFIX column from `list`")

    return parser.parse_args(argv)


async def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    engine = create_engine(get_settings().database_url)
    try:
        # A missing api_keys table would otherwise surface as a raw ProgrammingError
        await check_schema(engine)
        return await run(args, PostgresApiKeyStore(create_session_factory(engine)))
    finally:
        await engine.dispose()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
