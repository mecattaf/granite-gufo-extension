#!/usr/bin/env python3
"""Check compiled AOTriton forward coverage against an upstream NSV manifest.

CPU only; no code is executed from the archives. AKS2 is read according to
ROCm/aotriton c11b5b886a10a00f925f74133d38b3505e67ccd9/python/aks2.py.
The upstream tool currently creates AKS2 archives but has no listing operation.
Binary hashes are reported separately from coverage and numerical correctness.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import lzma
from pathlib import Path
import struct
import zipfile


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest(path: Path) -> dict[str, set[str]]:
    result = {}
    for line in path.read_text().splitlines():
        parts = line.split("\0")
        if not parts[0]:
            continue
        if len(parts) < 2 or parts[1] in result:
            raise ValueError("invalid or duplicate ZIP manifest entry")
        variant_manifest = Path(parts[0]).with_suffix(".nsv")
        result[parts[1]] = {
            row.split("\0")[1]
            for row in variant_manifest.read_text().splitlines() if row
        }
    if not result:
        raise ValueError("empty ZIP manifest")
    return result


def inventory(path: Path, expected: dict[str, set[str]], arch: str):
    result = {}
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("duplicate ZIP entries")
        missing = sorted(set(expected) - set(names))
        extra = sorted(set(names) - set(expected))
        for functional in sorted(set(expected) & set(names)):
            packed = archive.read(functional)
            magic, total, count, directory_bytes = struct.unpack_from("<4sIII", packed)
            if magic != b"AKS2":
                raise ValueError("unexpected AKS2 magic")
            unpacked = lzma.decompress(packed[16:])
            if len(unpacked) != total or directory_bytes > total:
                raise ValueError("invalid AKS2 uncompressed size")
            cursor = 0
            for _ in range(count):
                shared, threads, offset, size, length = struct.unpack_from(
                    "<IIIII", unpacked, cursor)
                encoded = unpacked[cursor + 20:cursor + 20 + length]
                cursor += 20 + length
                if not encoded or encoded[-1] != 0:
                    raise ValueError("invalid AKS2 kernel name")
                name = encoded[:-1].decode("utf-8")
                if offset + size > total - directory_bytes:
                    raise ValueError("invalid AKS2 image range")
                image = unpacked[directory_bytes + offset:directory_bytes + offset + size]
                if size and image[:4] != b"\x7fELF":
                    raise ValueError("compiled kernel is not an ELF image")
                if name.endswith(";;arch=" + arch):
                    key = (functional, name)
                    if key in result:
                        raise ValueError("duplicate AKS2 kernel entry")
                    result[key] = {"bytes": size, "shared": shared,
                                   "threads": threads, "sha256": sha256(image)}
            if cursor != directory_bytes:
                raise ValueError("invalid AKS2 directory size")
    return result, missing, extra


def key_digest(keys) -> str:
    return sha256(json.dumps(sorted(keys), separators=(",", ":")).encode())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--arch", default="gfx1151")
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--allow-extra-functionals", action="store_true",
                        help="inspect a broader reference package using this model's subset")
    parser.add_argument("--output", type=Path, required=True, help="new JSON report path")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("refusing existing report")
    expected = manifest(args.manifest)
    expected_keys = {(functional, name) for functional, names in expected.items()
                     for name in names if name.endswith(";;arch=" + args.arch)}
    actual, missing_functionals, extra_functionals = inventory(
        args.archive, expected, args.arch)
    missing = sorted(expected_keys - actual.keys())
    extra = sorted(actual.keys() - expected_keys)
    empty = sorted(key for key, value in actual.items() if not value["bytes"])
    passed = not (missing_functionals or missing or extra or empty)
    if extra_functionals and not args.allow_extra_functionals:
        passed = False
    report = {"schema": "granite.aotriton-inventory.v1", "pass": passed,
              "archive_sha256": sha256(args.archive.read_bytes()),
              "manifest_sha256": sha256(args.manifest.read_bytes()),
              "arch": args.arch, "functionals": len(expected),
              "allow_extra_functionals": args.allow_extra_functionals,
              "expected_kernels": len(expected_keys), "actual_kernels": len(actual),
              "key_set_sha256": key_digest(actual),
              "missing_functionals": missing_functionals,
              "extra_functional_count": len(extra_functionals),
              "missing_kernels": missing, "extra_kernels": extra, "empty_kernels": empty}
    if args.reference:
        reference, reference_missing, _ = inventory(args.reference, expected, args.arch)
        equal_keys = actual.keys() == reference.keys()
        reference_complete = not reference_missing and all(v["bytes"] for v in reference.values())
        shared = actual.keys() & reference.keys()
        report["reference"] = {
            "archive_sha256": sha256(args.reference.read_bytes()),
            "kernels": len(reference), "complete": reference_complete,
            "keys_equal": equal_keys,
            "key_set_sha256": key_digest(reference),
            "identical_binary_count": sum(actual[k]["sha256"] == reference[k]["sha256"] for k in shared),
            "shared_memory_differences": sum(actual[k]["shared"] != reference[k]["shared"] for k in shared),
            "block_thread_differences": sum(actual[k]["threads"] != reference[k]["threads"] for k in shared)}
        passed = passed and equal_keys and reference_complete
        report["pass"] = passed
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    print(json.dumps(report))
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
