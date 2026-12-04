#!/usr/bin/env python3
"""Report exact native/reference BF16 mismatches; no tolerance relaxation."""
import argparse
import json
from pathlib import Path
import numpy as np


def stages(root):
    result = {}
    for line in (root / "stages.tsv").read_text().splitlines():
        label, rows, width, filename = line.split("\t")
        result[label] = np.fromfile(root / filename,np.uint16).reshape(int(rows),int(width))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("native",type=Path)
    parser.add_argument("reference",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    actual, expected = stages(args.native), stages(args.reference)
    if actual.keys() != expected.keys():
        raise SystemExit(f"stage names differ: native={actual.keys()}, reference={expected.keys()}")
    reports = []
    for label, value in actual.items():
        reference = expected[label]
        if value.shape != reference.shape: raise SystemExit(f"{label}: shape mismatch")
        af = (value.astype(np.uint32)<<16).view(np.float32)
        ef = (reference.astype(np.uint32)<<16).view(np.float32)
        difference = np.abs(af-ef)
        mismatches = value != reference
        report = dict(stage=label,shape=list(value.shape),mismatches=int(mismatches.sum()),
                      elements=int(value.size),max_absolute_error=float(difference.max()),
                      rms_error=float(np.sqrt(np.mean(difference.astype(np.float64)**2))))
        reports.append(report)
        print(json.dumps(report),flush=True)
    args.output.write_text(json.dumps(reports,indent=2)+"\n")
    raise SystemExit(int(any(row["mismatches"] for row in reports)))


if __name__ == "__main__": main()
