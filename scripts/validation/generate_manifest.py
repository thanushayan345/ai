#!/usr/bin/env python3
"""Create or verify a deterministic SHA-256 manifest for an evidence directory."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
from tempfile import NamedTemporaryFile


def artifact_files(root, manifest):
    def raise_walk_error(error):
        raise error

    for directory, directories, files in os.walk(root, onerror=raise_walk_error):
        for name in (*directories, *files):
            path = Path(directory) / name
            if path.is_symlink():
                raise ValueError(f"symlink is not an evidence artifact: {path.relative_to(root)}")
        for name in files:
            path = Path(directory) / name
            if path != manifest:
                if not path.is_file():
                    raise ValueError(f"not a regular file: {path.relative_to(root)}")
                yield path


def inventory(root, manifest):
    result = {}
    for path in sorted(artifact_files(root, manifest)):
        digest = hashlib.sha256()
        size = 0
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
                size += len(block)
        result[path.relative_to(root).as_posix()] = {"sha256": digest.hexdigest(), "bytes": size}
    return result


def atomic_json(path, report):
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=".manifest-", delete=False,
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def require_text(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def expected_files(report):
    if not isinstance(report, dict) or type(report.get("schema_version")) is not int or report["schema_version"] != 1:
        raise ValueError("unsupported manifest schema")
    require_text(report.get("source_revision"), "source_revision")
    require_text(report.get("run_id"), "run_id")
    files = report.get("files")
    if not isinstance(files, list):
        raise ValueError("manifest files must be a list")
    result = {}
    for item in files:
        if not isinstance(item, dict):
            raise ValueError("manifest file entry must be an object")
        name = require_text(item.get("path"), "artifact path")
        path = PurePosixPath(name)
        if path.is_absolute() or ".." in path.parts or path.as_posix() != name or name == ".":
            raise ValueError(f"invalid artifact path: {name}")
        checksum, size = item.get("sha256"), item.get("bytes")
        if not isinstance(checksum, str) or not re.fullmatch(r"[a-f0-9]{64}", checksum):
            raise ValueError(f"invalid checksum: {name}")
        if type(size) is not int or size < 0 or name in result:
            raise ValueError(f"invalid size or duplicate artifact: {name}")
        result[name] = {"sha256": checksum, "bytes": size}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="action", required=True)
    for action in ("create", "verify"):
        command = subcommands.add_parser(action)
        command.add_argument("--root", type=Path, required=True)
        command.add_argument("--manifest", type=Path, help="defaults to ROOT/manifest.json")
        command.add_argument("--source-revision", required=action == "create")
        command.add_argument("--run-id", required=action == "create")
    args = parser.parse_args()
    try:
        root = args.root.resolve(strict=True)
        if not root.is_dir():
            raise ValueError(f"artifact root is not a directory: {root}")
        manifest_path = args.manifest if args.manifest is not None else root / "manifest.json"
        if manifest_path.is_symlink():
            raise ValueError("manifest path must not be a symlink")
        manifest = manifest_path.resolve()
        if args.action == "create":
            actual = inventory(root, manifest)
            atomic_json(manifest, {
                "schema_version": 1,
                "source_revision": require_text(args.source_revision, "source_revision"),
                "run_id": require_text(args.run_id, "run_id"),
                "files": [{"path": name, **fields} for name, fields in sorted(actual.items())],
            })
            print(f"Recorded {len(actual)} files in {manifest}")
        else:
            report = json.loads(manifest.read_text(encoding="utf-8"))
            expected = expected_files(report)
            for field in ("source_revision", "run_id"):
                value = getattr(args, field)
                if value is not None and value != report[field]:
                    raise ValueError(f"manifest {field} does not match")
            actual = inventory(root, manifest)
            diffs = {
                "missing": expected.keys() - actual.keys(),
                "unexpected": actual.keys() - expected.keys(),
                "modified": {name for name in actual.keys() & expected.keys()
                             if actual[name] != expected[name]},
            }
            for status, names in diffs.items():
                for name in sorted(names):
                    print(f"{status}: {name}", file=sys.stderr)
            if any(diffs.values()):
                return 1
            print(f"Verified {len(actual)} files in {manifest}")
    except (OSError, ValueError) as error:
        print(f"manifest error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
