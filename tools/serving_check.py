#!/usr/bin/env python3
"""Exercise the installed module through Gufo's real HTTP/cache host.

Run on compute inside runtime-test with the GPU allowed. This reuses the pinned
Gufo server lifecycle and SSE/metrics harness, starts only its own loopback
server, and writes a new evidence directory. Prefix checks are not complete-page
quality or headline performance results.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import hashlib
import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

GUFO_REVISION = "37f2000f4a46aea9a63e481c1fa26c7b014d4f21"
GUFO_HARNESS_FILES = {
    "tools/gufo/serving_bench.py": "6e85eec69a7aa6852472a79f7ddad0ae7505171a47fbbe0bc6518e31294db623",
    "tools/gufo/model_bench/servers.py": "29f08c51bd4d5324aed59efe86a6f2c267285d9fc61c61c6214b6f2d0890ee22",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gufo-checkout", type=Path, required=True)
    parser.add_argument("--gufo-bin", type=Path, required=True)
    parser.add_argument("--extensions-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--mtp", action="store_true")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--sessions", type=int, default=2)
    parser.add_argument("--conversation-check", action="store_true")
    parser.add_argument("--require-batched", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists() or args.max_tokens < 4 or args.sessions < 2:
        raise SystemExit("require a new output directory, >=4 tokens and >=2 sessions")
    # Compute receives a source-only staged checkout, without NAS Git metadata.
    # Verify the exact imported release files rather than trusting its path.
    for relative, expected in GUFO_HARNESS_FILES.items():
        if hashlib.sha256((args.gufo_checkout / relative).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"requires unchanged Gufo {GUFO_REVISION}: {relative}")
    sys.path.insert(0, str(args.gufo_checkout / "tools"))
    from gufo.model_bench.servers import Server
    from gufo.serving_bench import benchmark_sampling, run_request

    cases = json.loads(args.manifest.read_text())
    if len(cases) < 2:
        raise SystemExit("require two independent image cases")
    messages = []
    hashes = []
    for case in cases[:2]:
        path = Path(case["image"])
        if not path.is_absolute():
            path = args.manifest.parent / path
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if case.get("image_sha256") not in (None, digest):
            raise SystemExit("input checksum mismatch")
        media = "image/png" if data.startswith(b"\x89PNG\r\n\x1a\n") else "image/jpeg"
        hashes.append(digest)
        messages.append([{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url":
                f"data:{media};base64,{base64.b64encode(data).decode()}"}},
            {"type": "text", "text": case["prompt"]}]}])
    if hashes[0] == hashes[1]:
        raise SystemExit("image isolation needs different image contents")
    args.out.mkdir(parents=True)
    report = {"schema": "granite.serving-prefix.v1", "status": "running",
              "gufo_revision": GUFO_REVISION, "harness_files_sha256": GUFO_HARNESS_FILES,
              "model": args.model, "mtp": args.mtp,
              "max_tokens": args.max_tokens, "sessions": args.sessions,
              "image_sha256": hashes, "requests": {}, "checks": {},
              "scope": "real host prefix behavior; not full-page quality or speed qualification"}
    report_lock = threading.RLock()

    def save():
        with report_lock:
            temporary = args.out / "report.tmp"
            temporary.write_text(json.dumps(report, indent=2) + "\n")
            temporary.replace(args.out / "report.json")

    def require(value, label):
        report["checks"][label] = bool(value)
        save()
        if not value:
            raise AssertionError(label)

    def create_server(label, ram):
        server = Server([], "/health", args.out / f"{label}.log",
                        env={"GUFO_EXTENSIONS_DIR": str(args.extensions_dir)})
        server.command = [str(args.gufo_bin), "serve", "llm", "--model", str(args.model_dir),
                          "--served-model-name", args.model, "--host", "127.0.0.1",
                          "--port", str(server.port), "--sessions", str(args.sessions),
                          "--context", "32768", "--temperature", "0", "--top-k", "0",
                          "--top-p", "1", "--repeat-penalty", "1", "--max-tokens", str(args.max_tokens),
                          "--cache-ram-bytes", ram, "--cache-disk", str(args.out / "disk"),
                          "--cache-disk-bytes", str(2 << 30), "--speculative", "mtp" if args.mtp else "off"]
        return server

    def request(server, label, content, *, cache=True, temperature=0, extra=None, gate=None):
        observation = run_request(
            base_url=server.base_url, model=args.model, prompt="", messages=content,
            max_tokens=args.max_tokens, temperature=temperature, timeout_seconds=180,
            client_id=f"granite-serving-{label}", concurrency=min(args.sessions, 8) if gate else 1,
            repetition=0, request_index=0, case_id=label, start_gate=gate,
            cache_prompt=cache, extra_body=extra)
        with report_lock:
            report["requests"][label] = observation.public()
            save()
        return observation

    def post(server, payload):
        body = json.dumps(payload).encode()
        req = urllib.request.Request(server.base_url + "/v1/chat/completions", data=body,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=180) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"HTTP {error.code}: {error.read().decode()}") from error

    save()
    try:
        with create_server("ram", str(1 << 30)) as server:
            with urllib.request.urlopen(server.base_url + "/v1/models", timeout=10) as response:
                discovery = json.load(response)
            require(any(row["id"] == args.model for row in discovery["data"]), "model_discovery")
            cold = request(server, "cold", messages[0])
            require(cold.prompt_tokens > 0 and cold.completion_tokens > 0 and not cold.cache_hit,
                    "cold_request_executed")
            warm = request(server, "unchanged", messages[0])
            require(warm.completion_sha256 == cold.completion_sha256, "unchanged_retry_exact")
            require(warm.cached_prompt_tokens == warm.prompt_tokens and warm.prefill_tokens == 0,
                    "unchanged_retry_reuses_whole_prompt")
            other = request(server, "other-image", messages[1])
            require(other.cached_prompt_tokens == 0 and other.prefill_tokens == other.prompt_tokens,
                    "different_image_not_reused")
            peer_count = min(args.sessions, 8)
            gate = threading.Barrier(peer_count + 1)
            with concurrent.futures.ThreadPoolExecutor(max_workers=peer_count) as pool:
                peers = [pool.submit(request, server, f"peer-{i}", messages[i % 2], gate=gate)
                         for i in range(peer_count)]
                gate.wait()
                outputs = [future.result() for future in peers]
            require(all(output.completion_sha256 ==
                        (cold if i % 2 == 0 else other).completion_sha256
                        for i, output in enumerate(outputs)),
                    "interleaved_requests_isolated")
            if args.require_batched:
                require(max(output.physical_execution_width or 1 for output in outputs) >= peer_count,
                        "native_host_selected_full_batch_width")

            # Force sampled draft rejection/correction through a tiny grammar,
            # rather than assuming ordinary prose happens to reject a draft.
            grammar_messages = [{"role": "user", "content": "Return JSON with answer equal to 7."}]
            controls = {"seed": 1234, "response_format": {"type": "json_schema", "json_schema": {
                "name": "answer", "strict": True, "schema": {"type": "object",
                "properties": {"answer": {"type": "integer", "enum": [7]}},
                "required": ["answer"], "additionalProperties": False}}}}
            body = {"model": args.model, "messages": grammar_messages, "stream": False,
                    "max_tokens": args.max_tokens, "cache_prompt": True,
                    **benchmark_sampling(0.7, "gufo"), **controls}
            structured = post(server, body)["choices"][0]["message"]["content"]
            require(json.loads(structured) == {"answer": 7}, "sampled_json_schema")
            sample = request(server, "sampled-stream", grammar_messages,
                             temperature=0.7, extra=controls)
            replay = request(server, "sampled-replay", grammar_messages,
                             temperature=0.7, extra=controls)
            expected = hashlib.sha256(structured.encode()).hexdigest()
            require(sample.completion_sha256 == replay.completion_sha256 == expected,
                    "stream_nonstream_seeded_replay_exact")
            if args.mtp:
                require(sample.draft_tokens > 0 and sample.draft_accepted_tokens < sample.draft_tokens,
                        "sampled_draft_rejection_exercised")

            # Abandon a real stream after a content event, then immediately
            # retry. The native host owns cancellation and state invalidation.
            cancel_body = {"model": args.model, "messages": messages[0], "stream": True,
                           "max_tokens": 256, "cache_prompt": True,
                           **benchmark_sampling(0, "gufo")}
            req = urllib.request.Request(server.base_url + "/v1/chat/completions",
                    data=json.dumps(cancel_body).encode(), headers={"Content-Type": "application/json"})
            received = False
            with urllib.request.urlopen(req, timeout=30) as response:
                for line in response:
                    if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                        continue
                    event = json.loads(line[6:])
                    if any(choice.get("delta", {}).get("content") for choice in event.get("choices", [])):
                        received = True
                        break
            require(received, "stream_cancelled_after_real_content")
            after = request(server, "after-cancel", messages[0])
            require(after.completion_sha256 == cold.completion_sha256, "retry_after_cancel_exact")
            if args.conversation_check:
                # Exercise Gufo's documented six-turn session boundary check.
                # Semantic recall is recorded, not assumed for a document model.
                turns = [
                    "Remember the codeword maple and the number 17. Reply OK.",
                    "Explain that remembered fact in detail.",
                    "Which codeword and number did I ask you to remember?",
                    "Update the remembered fact to codeword cedar and number 29. Reply OK.",
                    "Recall the updated codeword and number.",
                    "Return JSON with answer equal to 7.",
                ]
                report["conversation"] = {}
                for temperature in (0.0, 0.6):
                    histories = []
                    for repetition in range(2):
                        history, observations = [], []
                        for index, turn in enumerate(turns):
                            history.append({"role": "user", "content": turn})
                            payload = {"model": args.model, "messages": history,
                                       "stream": False, "cache_prompt": True,
                                       "max_tokens": 1 if index == 1 else args.max_tokens,
                                       "seed": 7, **benchmark_sampling(temperature, "gufo")}
                            if index == 5:
                                payload["response_format"] = controls["response_format"]
                            response = post(server, payload)
                            choice = response["choices"][0]
                            text = choice["message"]["content"]
                            observations.append({
                                "completion_sha256": hashlib.sha256(text.encode()).hexdigest(),
                                "finish_reason": choice["finish_reason"],
                                "usage": response["usage"],
                            })
                            history.append({"role": "assistant", "content": text})
                        histories.append(observations)
                    label = "greedy" if temperature == 0 else "sampled"
                    report["conversation"][label] = histories
                    require([x["completion_sha256"] for x in histories[0]] ==
                            [x["completion_sha256"] for x in histories[1]],
                            f"six_turn_{label}_seeded_replay")
                    require(histories[0][1]["finish_reason"] == "length" and
                            histories[0][-1]["finish_reason"] == "stop",
                            f"six_turn_{label}_mixed_stop_boundaries")
            require(server.process.poll() is None, "ram_server_alive_before_owned_stop")
        require(server.process.returncode == 0, "ram_server_exit_zero")
        with create_server("disk-restart", "off") as server:
            restored = request(server, "disk-restored", messages[0])
            require(restored.completion_sha256 == cold.completion_sha256,
                    "restart_disk_restore_exact")
            require(restored.cached_prompt_tokens == restored.prompt_tokens and restored.prefill_tokens == 0,
                    "restart_reuses_disk_whole_prompt")
            require(server.process.poll() is None, "disk_server_alive_before_owned_stop")
        require(server.process.returncode == 0, "disk_server_exit_zero")
        report["status"] = "pass"
    except BaseException as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        save()
        raise
    save()
    print(json.dumps(report["checks"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
