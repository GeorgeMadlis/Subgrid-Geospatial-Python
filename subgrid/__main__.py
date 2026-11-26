"""Acquire an input file and record its provenance."""

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shutil
from tempfile import mkdtemp
from urllib.parse import urlsplit
from urllib.request import urlopen


def acquire(args):
    root = Path("data/raw")
    target = root / args.asset_id
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.asset_id):
        raise ValueError("Use a single alphanumeric asset ID with optional dots, dashes or underscores.")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.name) or args.name.lower() == "manifest.json":
        raise ValueError("Choose a simple filename other than manifest.json.")
    if target.exists():
        raise FileExistsError(target)

    source = urlsplit(args.source)
    if source.scheme and (
        source.scheme != "https" or not source.hostname or source.username
        or source.password or source.query or source.fragment
    ):
        raise ValueError("Use a local file or an HTTPS URL without credentials, query or fragment.")

    root.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=".acquire-", dir=root))
    try:
        digest = hashlib.sha256()
        size = 0
        with ExitStack() as stack:
            if source.scheme:
                stream = stack.enter_context(urlopen(args.source, timeout=60))
                if stream.headers.get_content_type() == "text/html":
                    raise ValueError("Received HTML. Use a direct asset URL or import an exported file.")
            else:
                stream = stack.enter_context(Path(args.source).expanduser().open("rb"))
            output = stack.enter_context((staging / args.name).open("wb"))
            while chunk := stream.read(1024 * 1024):
                output.write(chunk)
                digest.update(chunk)
                size += len(chunk)
        checksum = digest.hexdigest()
        if size == 0:
            raise ValueError("The input file is empty.")
        if args.sha256 and checksum != args.sha256.lower():
            raise ValueError("SHA-256 mismatch.")

        manifest = {
            "asset_id": args.asset_id,
            "filename": args.name,
            "source": args.source if source.scheme else Path(args.source).name,
            "source_kind": "https" if source.scheme else "local",
            "reference": args.reference,
            "acquired_utc": datetime.now(timezone.utc).isoformat(),
            "bytes": size,
            "sha256": checksum,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print(target / "manifest.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("acquire", help="Download or import one input file")
    command.add_argument("asset_id")
    command.add_argument("source", help="Local path or direct HTTPS asset URL")
    command.add_argument("--name", required=True, help="Output filename")
    command.add_argument("--reference", required=True, help="Source note or provider export reference")
    command.add_argument("--sha256", help="Expected SHA-256 digest")
    args = parser.parse_args()
    try:
        acquire(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Acquisition failed: {error}\n")


if __name__ == "__main__":
    main()
