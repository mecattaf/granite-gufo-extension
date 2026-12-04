#!/usr/bin/env python3
"""Benchmark local page/crop requests with Gufo's own serving measurement code.

Thin image-corpus adapter for Gufo's serving benchmark. Accepts the exact stock
v0.39.0 harness or the separately pinned finish-reason reporting fix. The
upstream request/SSE/usage/timing implementation is reused directly.
Run on the compute host. This tool starts no server and downloads no models.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import statistics
import sys
import threading
from pathlib import Path

GUFO_REVISION = "ca42c1761cc900cd823961e58d9c02ee9bf86133"
HARNESS_REVISIONS = {
    "afcb069b36fe7e55d06e6496db959c8d7618097389a728b0ef2501c6584cb6f4": GUFO_REVISION,
    "6e85eec69a7aa6852472a79f7ddad0ae7505171a47fbbe0bc6518e31294db623":
        "5ce3ad36be9ed25a3048daf41086cf554790d6ed",
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gufo-checkout", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--runtime-label", required=True)
    parser.add_argument("--precision", required=True)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="JSON array: id, image, prompt, optional expected_output_sha256/expected_finish")
    parser.add_argument("--fingerprint", type=Path, required=True)
    parser.add_argument("--endpoint-profile", choices=("gufo", "openai"), default="gufo")
    parser.add_argument("--concurrency", default="1,2,4")
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--cache-prompt", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing existing evidence file: {args.out}")
    levels = [int(value) for value in args.concurrency.split(",")]
    if not levels or min(levels) < 1 or args.repetitions < 1 or args.warmup < 0 or args.max_tokens < 1:
        raise SystemExit("invalid benchmark dimensions")
    reference = args.gufo_checkout / "tools/gufo/serving_bench.py"
    harness_hash = hashlib.sha256(reference.read_bytes()).hexdigest()
    if harness_hash not in HARNESS_REVISIONS:
        raise SystemExit("requires an exact explicitly pinned Gufo serving benchmark")
    revision = HARNESS_REVISIONS[harness_hash]
    sys.path.insert(0, str(args.gufo_checkout / "tools"))
    from gufo.serving_bench import run_request

    cases = json.loads(args.manifest.read_text())
    if not isinstance(cases, list) or not cases:
        raise SystemExit("manifest must contain a nonempty array of page/crop cases")
    prepared = []
    for case in cases:
        image_path = Path(case["image"])
        if not image_path.is_absolute():
            image_path = args.manifest.parent / image_path
        data = image_path.read_bytes()
        media = "image/png" if data.startswith(b"\x89PNG\r\n\x1a\n") else "image/jpeg"
        if not (media == "image/png" or data.startswith(b"\xff\xd8")):
            raise SystemExit("benchmark inputs must be PNG or JPEG")
        image_hash = sha256(data)
        if case.get("image_sha256") not in (None, image_hash):
            raise SystemExit(f"input checksum mismatch: {case['id']}")
        prepared.append({
            "id": case["id"], "category": case.get("category", "document"),
            "image_sha256": image_hash, "prompt_sha256": sha256(case["prompt"].encode()),
            "expected_output_sha256": case.get("expected_output_sha256"),
            "expected_finish": case.get("expected_finish"),
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:{media};base64,{base64.b64encode(data).decode()}"}},
                {"type": "text", "text": case["prompt"]}]}],
        })
    report = {
        "schema": "granite.page-benchmark.v1", "status": "running",
        "runtime_label": args.runtime_label, "precision": args.precision,
        "corpus_sha256": sha256(args.manifest.read_bytes()),
        "gufo_harness_revision": revision,
        "gufo_harness_sha256": sha256((args.gufo_checkout / "tools/gufo/serving_bench.py").read_bytes()),
        "fingerprint": json.loads(args.fingerprint.read_text()),
        "settings": {"model": args.model, "max_tokens": args.max_tokens, "repetitions": args.repetitions,
                     "warmup": args.warmup, "concurrency": levels, "cache_prompt": args.cache_prompt,
                     "endpoint_profile": args.endpoint_profile, "temperature": 0},
        "inputs": [{key: value for key, value in case.items() if key != "messages"} for case in prepared],
        "rounds": [], "summaries": {}, "errors": [],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def save() -> None:
        args.out.write_text(json.dumps(report, indent=2) + "\n")

    def round_(cases_, concurrency, repetition, group, warmup=False):
        barrier = threading.Barrier(concurrency + 1)

        def execute(index):
            case = cases_[index]
            observation = run_request(
                base_url=args.base_url, model=args.model, prompt="", messages=case["messages"],
                max_tokens=args.max_tokens, temperature=0, timeout_seconds=args.timeout,
                client_id=f"granite-c{concurrency}-r{repetition}-g{group}-i{index}-w{int(warmup)}",
                concurrency=concurrency, repetition=repetition, request_index=index,
                case_id=case["id"], category=case["category"], start_gate=barrier,
                endpoint_profile=args.endpoint_profile, cache_prompt=args.cache_prompt)
            result = observation.public()
            expected = case["expected_output_sha256"]
            result["reference_output_match"] = None if expected is None else observation.completion_sha256 == expected
            result["verified_complete_page"] = bool(expected and result["reference_output_match"]
                                                      and case["expected_finish"] == "eos"
                                                      and getattr(observation, "finish_reason", None) == "stop"
                                                      and observation.completion_tokens < args.max_tokens)
            return observation, result

        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [executor.submit(execute, index) for index in range(concurrency)]
            barrier.wait()
            outcomes = [future.result() for future in futures]
        span = max(item[0].finished_at for item in outcomes) - min(item[0].started_at for item in outcomes)
        tokens = sum(item[0].completion_tokens for item in outcomes)
        return {"concurrency": concurrency, "repetition": repetition, "group": group,
                "warmup": warmup, "wall_seconds": span,
                "aggregate_output_tokens_per_second": tokens / span,
                "requests_per_hour": concurrency * 3600 / span,
                "verified_pages_per_hour": concurrency * 3600 / span
                    if all(item[1]["verified_complete_page"] for item in outcomes) else None,
                "requests": [item[1] for item in outcomes]}

    save()
    try:
        for concurrency in levels:
            # Pad only the last group, explicitly retaining every repeated case.
            groups = [[prepared[(start + index) % len(prepared)] for index in range(concurrency)]
                      for start in range(0, len(prepared), concurrency)]
            for warmup in range(args.warmup):
                # Lazy allocation and kernel plans vary with every image and
                # prompt shape. Match the legacy adapter's complete-corpus
                # warmup, retaining all observations outside headline totals.
                for group, cases_ in enumerate(groups):
                    report["rounds"].append(round_(cases_, concurrency, warmup, group, True))
                    save()
            for repetition in range(args.repetitions):
                for group, cases_ in enumerate(groups):
                    report["rounds"].append(round_(cases_, concurrency, repetition, group))
                    save()
            rounds = [item for item in report["rounds"] if item["concurrency"] == concurrency and not item["warmup"]]
            requests = [request for item in rounds for request in item["requests"]]
            span = sum(item["wall_seconds"] for item in rounds)
            output = sum(request["completion_tokens"] for request in requests)
            drafted = sum(request["draft_tokens"] for request in requests)
            accepted = sum(request["draft_accepted_tokens"] for request in requests)
            ttft = [request["client_ttft_ms"] for request in requests
                    if request["client_ttft_ms"] is not None]
            report["summaries"][str(concurrency)] = {
                "requests": len(requests), "wall_seconds": span,
                "aggregate_output_tokens_per_second": output / span,
                "requests_per_hour": len(requests) * 3600 / span,
                "verified_pages_per_hour": len(requests) * 3600 / span
                    if all(request["verified_complete_page"] for request in requests) else None,
                "median_client_ttft_ms": statistics.median(ttft) if ttft else None,
                "draft_tokens": drafted, "accepted_draft_tokens": accepted,
                "draft_acceptance": accepted / drafted if drafted else None,
                "reference_output_matches": sum(request["reference_output_match"] is True for request in requests),
            }
            save()
        report["status"] = "complete"
    except Exception as error:
        report["status"] = "failed"
        report["errors"].append(f"{type(error).__name__}: {error}")
        save()
        raise
    save()
    print(json.dumps(report["summaries"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
