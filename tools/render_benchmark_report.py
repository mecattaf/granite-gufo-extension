#!/usr/bin/env python3
"""Render SHA-pinned, completed page benchmarks into one offline HTML file.

No benchmark is run. Sources are local JSON files, never URLs. Full images,
outputs and token sequences stay private; only reviewed selected cells are shown.
See reports/README.md for the input
manifest and the optional curated measurement schema.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path

MODELS = {"docling-2b": "Granite Docling V2 2B", "vision-5.0-4b": "Granite Vision 5.0 4B"}
PRECISIONS = {"BF16", "F16", "Q4_K_M/F16"}
RUNTIMES = {"native-gufo", "transformers", "loom-standalone", "loom-gufo"}
QUALITIES = {"exact_ids", "exact_output", "different", "unchecked"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value, name, *, zero=False):
    require(type(value) in (int, float) and math.isfinite(value), f"{name}: expected finite real number")
    require(value >= 0 if zero else value > 0, f"{name}: invalid measurement")
    return value


def count(value, name, *, zero=False):
    number(value, name, zero=zero)
    require(type(value) is int, f"{name}: expected integer")
    return value


def text(value, name):
    require(isinstance(value, str) and value.strip(), f"{name}: expected nonempty text")
    return value


def read_json(path):
    def reject_constant(value):
        raise ValueError(f"{path.name}: nonfinite JSON constant {value}")
    return json.loads(path.read_bytes(), parse_constant=reject_constant)


def artifact(reference, root, *, reviewed_cells=False):
    require(isinstance(reference, dict), "artifact: expected path and SHA256")
    path = root / text(reference.get("path"), "artifact.path")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require(reference.get("sha256") == digest, f"{path.name}: SHA256 mismatch")
    source = read_json(path)
    require(isinstance(source, dict), f"{path.name}: expected a JSON object")
    complete = source.get("status") == "complete"
    require(complete or reviewed_cells and source.get("schema") == "granite.reviewed-cell-examples.v1",
            f"{path.name}: benchmark is not complete")
    require(not source.get("errors") and not source.get("error"), f"{path.name}: benchmark contains errors")
    return source, {"file": path.name, "sha256": digest, "schema": source.get("schema")}


def quality(row):
    if row.get("reference_ids_match") is False or row.get("reference_output_match") is False:
        return "different"
    if row.get("reference_ids_match") is True:
        return "exact_ids"
    return "exact_output" if row.get("reference_output_match") is True else "unchecked"


def reviewed_examples(references, root):
    result = []
    require(isinstance(references, list), "quality_examples must be an array")
    for reference in references:
        source, provenance = artifact(reference["artifact"], root, reviewed_cells=True)
        pointer = text(reference.get("pointer"), "quality example JSON pointer")
        require(pointer.startswith("/"), "quality example pointer must start with /")
        cell = source
        for token in pointer[1:].split("/"):
            key = token.replace("~1", "/").replace("~0", "~")
            cell = cell[int(key)] if isinstance(cell, list) else cell[key]
        require(isinstance(cell, dict) and cell.get("reviewed") is True, "example cell must be explicitly reviewed")
        record = {key: text(cell.get(key), f"example.{key}") for key in ("case_id", "location", "source_of_expected", "assessment")}
        record["scope"] = text(cell.get("scope", source.get("scope")), "example comparison scope")
        require(isinstance(cell.get("expected"), str), "example.expected must be a string (empty for a blank cell)")
        record["expected"] = cell["expected"]
        for version in ("before", "after"):
            value = cell[version]
            precision = {"Q4_K_M language + F16 projector": "Q4_K_M/F16"}.get(value.get("precision"), value.get("precision"))
            require(precision in PRECISIONS, "example precision must be explicit")
            require(isinstance(value.get("text"), str), "example text must be a string (empty for a blank cell)")
            record[version] = {"label": text(value.get("label"), "example runtime"),
                               "precision": precision, "text": value["text"]}
        record["provenance"] = provenance | {"pointer": pointer}
        result.append(record)
    return result


def observation(row, seconds, tokens, quality_status, finish, verified=False):
    require(quality_status in QUALITIES, "unknown quality status")
    require(finish in {"eos", "stop", "length", "unknown"}, "unknown finish status")
    return {"case_id": text(row.get("case_id"), "case_id"),
            "seconds": number(seconds, "request latency"),
            "output_tokens": count(tokens, "output tokens", zero=True),
            "quality": quality_status, "finish": finish,
            "verified_complete_page": bool(verified)}


def extract(source, candidate):
    """Use raw observations, exclude warmup, and recompute aggregate metrics."""
    fingerprint = source.get("fingerprint") or {}
    require(isinstance(fingerprint, dict), "measurement fingerprint must be an object")
    require(source.get("timing_qualified") is not False and
            fingerprint.get("timing_qualified") is not False,
            "measurement explicitly marks its timings unqualified")
    schema = source.get("schema")
    settings = source.get("settings", {})
    requested_width = count(candidate.get("width"), "candidate.width")
    samples, rounds, workload = [], [], Counter()
    corpus = source.get("corpus_sha256", source.get("input_manifest_sha256"))
    require(isinstance(corpus, str) and re.fullmatch(r"[0-9a-f]{64}", corpus), "source requires a corpus SHA256")
    repetitions = count(settings.get("repetitions"), "repetitions")
    output_limit = count(settings.get("max_tokens"), "max_tokens")
    inputs = source.get("inputs")
    require(isinstance(inputs, list) and inputs, "source requires independent ordered input metadata")
    require(all(isinstance(item, dict) for item in inputs), "input metadata must contain objects")
    input_order = [text(item.get("id"), "inputs.id") for item in inputs]
    require(len(set(input_order)) == len(input_order), "input IDs must be unique; padding needs explicit IDs")
    require(len(input_order) % requested_width == 0, "inputs must explicitly fill every declared-width group")
    if schema == "granite.page-benchmark.v1":
        token_convention = ("Gufo API completion_tokens; excludes terminating EOS"
                            if candidate["runtime"] == "native-gufo" else
                            candidate.get("token_count_convention", "Server API completion_tokens; EOS inclusion not established"))
        token_rate_label = "API tokens/s"
        require(requested_width in settings.get("concurrency", []), "width absent from HTTP benchmark")
        inputs = {item["id"]: item for item in inputs}
        selected = [r for r in source["rounds"] if not r.get("warmup") and r["concurrency"] == requested_width]
        for group in selected:
            group_samples = []
            for row in group["requests"]:
                finish = row.get("finish_reason")
                reference = inputs[row["case_id"]]
                expected_hash = reference.get("expected_output_sha256")
                require(expected_hash is None or re.fullmatch(r"[0-9a-f]{64}", expected_hash), "invalid reference hash")
                matched = expected_hash is not None and row.get("completion_sha256") == expected_hash
                require(row.get("reference_output_match") is (matched if expected_hash is not None else None),
                        "HTTP reference result contradicts retained hashes")
                verified = (matched and reference.get("expected_finish") == "eos" and finish == "stop"
                            and row["completion_tokens"] < output_limit)
                require(row.get("verified_complete_page") is verified, "HTTP verified-page flag contradicts actual stop/hash/limit")
                group_samples.append(observation(row, number(row["wall_ms"], "wall_ms") / 1000,
                                                   row["completion_tokens"], quality(row),
                                                   finish if finish in {"stop", "length"} else "unknown", verified))
            rounds.append({"repetition": count(group["repetition"], "repetition index", zero=True),
                           "seconds": number(group["wall_seconds"], "round duration"), "requests": group_samples})
        cache = settings.get("cache_prompt")
        require(type(cache) is bool, "HTTP cache setting must be explicit")
        mode = "request concurrency"
    elif schema == "granite.legacy-docling-benchmark.v1":
        token_convention = "Raw generated-ID count; includes actual terminating EOS"
        token_rate_label = "raw tokens/s, incl. EOS"
        require(candidate["model"] == "docling-2b", "legacy Docling source cannot label Vision")
        require(requested_width == settings.get("batch"), "width differs from static batch")
        for group in source["batches"]:
            if group.get("warmup"):
                continue
            seconds = number(group["seconds_end_to_end"], "batch duration")
            group_samples = []
            for row in group["requests"]:
                eos = row.get("finish") == "eos" and row.get("actual_eos_token_id") is not None
                verified = (row.get("verified_complete_page") is True and eos
                            and row.get("reference_output_match") is True and row.get("reference_ids_match") is not False
                            and row["output_tokens"] < output_limit)
                require(not row.get("verified_complete_page") or verified, "legacy verified flag contradicts EOS/hash/limit")
                group_samples.append(observation(row, seconds, row["output_tokens"], quality(row),
                                                "eos" if eos else "length" if row.get("finish") == "length" else "unknown", verified))
            rounds.append({"repetition": count(group["repetition"], "repetition index", zero=True),
                           "seconds": seconds, "requests": group_samples})
        cache, mode = False, "static batch"
    elif schema == "granite.measured-page-benchmark.v1":
        token_convention = text(settings.get("token_count_convention"), "curated token_count_convention")
        token_rate_label = "reported tokens/s"
        require(source.get("origin") == "local-measured" and source.get("scope") == "end-to-end-pages",
                "curated sources must be local, end-to-end page measurements")
        require(settings.get("width") == requested_width, "curated width differs")
        cache, mode = settings.get("cache_prompt"), settings.get("width_kind")
        require(type(cache) is bool and mode in {"request concurrency", "static batch"}, "explicit cache/width kind required")
        for group in source["rounds"]:
            if group.get("warmup"):
                continue
            group_samples = []
            for row in group["requests"]:
                verified = (row.get("verified_complete_page") is True and row["finish"] in {"eos", "stop"}
                            and row["quality"] in {"exact_ids", "exact_output"} and row["output_tokens"] < output_limit)
                require(not row.get("verified_complete_page") or verified, "curated verified flag contradicts finish/fidelity/limit")
                group_samples.append(observation(row, row["wall_seconds"], row["output_tokens"], row["quality"], row["finish"], verified))
            rounds.append({"repetition": count(group["repetition"], "repetition index", zero=True),
                           "seconds": number(group["wall_seconds"], "round duration"), "requests": group_samples})
    else:
        raise ValueError(f"unsupported measurement schema: {schema!r}; source-reported or operator probes are not page benchmarks")
    require(source.get("precision") == candidate["precision"], "precision label differs from measured artifact")
    for group in rounds:
        require(group["requests"], "empty measured round")
        require(len(group["requests"]) == requested_width, "round request count differs from declared width")
        samples.extend(group["requests"])
        workload.update(row["case_id"] for row in group["requests"])
    require(samples, "no measured observations (warmup is excluded)")
    cycles = {}
    for group in rounds:
        cycle = cycles.setdefault(group["repetition"], {"seconds": 0, "case_order": []})
        cycle["seconds"] += group["seconds"]
        cycle["case_order"].extend(row["case_id"] for row in group["requests"])
    require(len(cycles) == repetitions, "incomplete measured repetitions")
    require(all(cycle["case_order"] == input_order for cycle in cycles.values()),
            "measured cycle differs from complete input order")
    elapsed = number(sum(r["seconds"] for r in rounds), "measured duration")
    tokens = sum(r["output_tokens"] for r in samples)
    counts = Counter(r["quality"] for r in samples)
    finishes = Counter(r["finish"] for r in samples)
    verified = sum(r["verified_complete_page"] for r in samples)
    return {"requests": len(samples), "seconds_total": elapsed,
            "requests_per_cycle": len(input_order), "input_case_order": input_order,
            "cycle_case_order": next(iter(cycles.values()))["case_order"],
            "median_cycle_seconds": statistics.median(cycle["seconds"] for cycle in cycles.values()),
            "median_request_seconds": statistics.median(r["seconds"] for r in samples),
            "requests_per_hour": number(len(samples) * 3600 / elapsed, "request throughput"),
            "verified_requests": verified,
            "verified_pages_per_hour": len(samples) * 3600 / elapsed if verified == len(samples) else None,
            "output_tokens_per_second": number(tokens / elapsed, "token throughput", zero=True),
            "token_count_convention": token_convention, "token_rate_label": token_rate_label,
            "quality": dict(counts), "finishes": dict(finishes),
            "width": requested_width, "width_kind": mode, "cache_prompt": cache,
            "corpus_sha256": corpus, "max_tokens": output_limit,
            "workload": dict(workload), "rounds": rounds}


def prepare(manifest, root):
    require(manifest.get("schema") == "granite.benchmark-report.v1", "unknown report manifest schema")
    text(manifest.get("title"), "title")
    text(manifest.get("method"), "method")
    require(set(manifest.get("models", {})) == set(MODELS), "report requires both distinct models")
    records, ids = {}, set()
    for model, title in MODELS.items():
        section = manifest["models"][model]
        text(section.get("workload"), "workload")
        decision = section.get("precision_decision")
        require(isinstance(decision, dict), "each model requires a precision_decision")
        require(decision.get("chosen_format") in PRECISIONS | {None}, "unknown precision decision")
        text(decision.get("reason"), "precision_decision.reason")
        require(isinstance(decision.get("evidence_candidates"), list), "precision decision requires evidence candidate IDs")
        rows = []
        for candidate in section.get("candidates", []):
            row = dict(candidate, model=model)
            identifier = text(row.get("id"), "candidate.id")
            require(identifier not in ids, "duplicate candidate ID")
            ids.add(identifier)
            text(row.get("label"), "candidate.label")
            text(row.get("comparison_group"), "comparison_group")
            require(row.get("runtime") in RUNTIMES, "unknown runtime label")
            require(row.get("precision") in PRECISIONS, "explicit BF16, F16 or Q4_K_M/F16 label required")
            require(type(row.get("mtp")) is bool, "explicit MTP on/off required")
            require(not row["mtp"] or model == "docling-2b", "Vision has no published trained MTP")
            require(row.get("stage") in {"before", "accepted-after", "control"}, "candidate stage must be explicit")
            require(row["stage"] == "control" or row["runtime"] == "native-gufo", "before/after stages are native Gufo only")
            require(row.get("stage") != "accepted-after" or row.get("accepted_optimizations"), "after rows require named accepted optimizations")
            optimizations = row.get("accepted_optimizations", [])
            require(isinstance(optimizations, list) and all(isinstance(item, str) and item.strip() for item in optimizations),
                    "accepted_optimizations must list named accepted changes")
            source, provenance = artifact(row["artifact"], root)
            require("mtp" not in source or source["mtp"] is row["mtp"], "MTP label differs from measured artifact")
            row["measurement"] = extract(source, row)
            row["provenance"] = provenance
            # Only these curated labels and extracted numeric observations enter the download.
            rows.append({key: row[key] for key in ("id", "label", "model", "runtime", "precision", "mtp", "stage",
                                                  "comparison_group", "measurement", "provenance")} |
                        {"baseline": row.get("baseline"), "accepted_optimizations": row.get("accepted_optimizations", [])})
        records[model] = rows
        evidence = decision["evidence_candidates"]
        require(all(identifier in {row["id"] for row in rows} for identifier in evidence), "precision decision cites an unknown candidate")
        if decision["chosen_format"] is not None:
            require(evidence and any(row["id"] in evidence and row["precision"] == decision["chosen_format"] for row in rows),
                    "chosen precision requires completed evidence in that format")
    all_rows = {row["id"]: row for rows in records.values() for row in rows}
    for row in all_rows.values():
        if not row["baseline"]:
            continue
        require(row["baseline"] in all_rows, "unknown comparison baseline")
        baseline = all_rows[row["baseline"]]
        require(baseline["id"] != row["id"] and baseline["model"] == row["model"], "baseline must be a different run of the same model")
        require(baseline["comparison_group"] == row["comparison_group"], "relative comparisons require a matched group")
        for key in ("corpus_sha256", "cycle_case_order", "max_tokens", "cache_prompt", "width", "width_kind"):
            require(baseline["measurement"][key] == row["measurement"][key], f"relative comparison differs in {key}")
    report = {"schema": "granite.benchmark-report-measurements.v1", "title": manifest["title"],
            "method": manifest["method"], "models": {key: {"title": MODELS[key], "workload": manifest["models"][key]["workload"],
                                                            "precision_decision": {field: manifest["models"][key]["precision_decision"][field]
                                                                                   for field in ("chosen_format", "reason", "evidence_candidates")},
                                                            "quality_examples": reviewed_examples(manifest["models"][key].get("quality_examples", []), root),
                                                            "candidates": rows} for key, rows in records.items()}}
    if "case_comparisons" in manifest:
        report["case_comparisons"] = prepare_case_comparisons(manifest["case_comparisons"], root)
    return report


def prepare_case_comparisons(groups, root):
    require(isinstance(groups, list), "case_comparisons must be an array")
    result, identifiers = [], set()
    for group in groups:
        require(isinstance(group, dict), "case comparison must be an object")
        identifier = text(group.get("id"), "case comparison ID")
        require(identifier not in identifiers, "duplicate case comparison ID")
        identifiers.add(identifier)
        model = group.get("model")
        require(model in MODELS, "unknown case comparison model")
        case_id = text(group.get("case_id"), "case comparison case_id")
        label = text(group.get("label"), "case comparison label")
        scope = text(group.get("scope"), "case comparison scope")
        corpus = text(group.get("corpus_sha256"), "case comparison corpus SHA256")
        candidates = group.get("candidates")
        require(isinstance(candidates, list) and candidates, "case comparison needs completed candidates")
        # Reuse the complete source, precision, observation and baseline checks.
        nested = prepare({"schema": "granite.benchmark-report.v1", "title": label, "method": scope,
                          "models": {key: {"workload": scope,
                                           "precision_decision": {"chosen_format": None, "reason": scope,
                                                                  "evidence_candidates": []},
                                           "candidates": candidates if key == model else []}
                                     for key in MODELS}}, root)
        rows = nested["models"][model]["candidates"]
        settings = None
        for row in rows:
            measured = row["measurement"]
            require(measured["width"] == 1 and measured["requests_per_cycle"] == 1,
                    "single-case latency requires C1 or B1 with one request per cycle")
            require(measured["input_case_order"] == measured["cycle_case_order"] == [case_id],
                    "single-case latency differs from the explicit case order")
            require(measured["corpus_sha256"] == corpus, "single-case corpus differs from declared corpus")
            finishes = measured["finishes"]
            require(finishes.get("eos", 0) + finishes.get("stop", 0) == measured["requests"],
                    "single-case latency requires actual complete EOS or stop on every request")
            current = (measured["max_tokens"], measured["cache_prompt"])
            require(settings is None or settings == current, "single-case output limit or cache setting differs")
            settings = current
        result.append({"id": identifier, "model": model, "case_id": case_id, "label": label,
                       "scope": scope, "corpus_sha256": corpus, "candidates": rows})
    return result


def escaped(value):
    return html.escape(str(value), quote=True)


def render_case_comparisons(groups, model):
    sections = []
    for group in groups:
        if group["model"] != model:
            continue
        body = []
        for row in group["candidates"]:
            measured = row["measurement"]
            n = measured["requests"]
            matches = measured["quality"].get("exact_ids", 0) + measured["quality"].get("exact_output", 0)
            width = "C1" if measured["width_kind"] == "request concurrency" else "B1"
            detail = f"{row['precision']} · {width} · {'MTP' if row['mtp'] else 'AR'}"
            cache = "prompt cache on" if measured["cache_prompt"] else "prompt cache off"
            body.append(f'''<tr><th scope="row">{escaped(row['label'])}<span class="detail">{escaped(detail)}</span>
<details class="run-source"><summary>Source and settings</summary><p>{cache} · {n} measured requests<br><code>{escaped(row['provenance']['file'])}</code><br>SHA256 <code>{row['provenance']['sha256']}</code></p></details></th>
<td data-label="Complete request"><strong>{measured['median_request_seconds']:.2f} s</strong></td>
<td data-label="Reference / finish">Reference match: {matches}/{n}<span class="detail">EOS / stop: {n}/{n}</span></td></tr>''')
        sections.append(f'''<h3>{escaped(group['label'])}</h3><p class="intro">{escaped(group['scope'])} One fixed case at C1/B1; this is a latency comparison, not full-corpus throughput or overall accuracy.</p>
<table class="case-latencies"><thead><tr><th scope="col">Measured run</th><th scope="col">Median complete request ↓</th><th scope="col">Reference / finish</th></tr></thead><tbody>{''.join(body)}</tbody></table>''')
    return "".join(sections)


def render(report):
    all_rows = {row["id"]: row for section in report["models"].values() for row in section["candidates"]}
    sections = []
    for model, section in report["models"].items():
        rows = section["candidates"]
        require(rows, f"{MODELS[model]}: no completed measurements; HTML was not generated")
        max_latency = max(row["measurement"]["median_cycle_seconds"] for row in rows)
        max_rate = max(row["measurement"]["requests_per_hour"] for row in rows)
        body = []
        for row in rows:
            measured = row["measurement"]
            q = measured["quality"]
            n = measured["requests"]
            matches = q.get("exact_ids", 0) + q.get("exact_output", 0)
            if q.get("exact_ids") and not q.get("exact_output"):
                quality_label = f"Reference IDs: {matches}/{n}"
            elif matches or q.get("different"):
                quality_label = f"Reference match: {matches}/{n}"
            else:
                quality_label = f"Reference unchecked: {q.get('unchecked', 0)}/{n}"
            finishes = measured["finishes"]
            finish_label = f"EOS / stop: {finishes.get('eos', 0) + finishes.get('stop', 0)}/{n}"
            if finishes.get("length"):
                finish_label += f" · limit: {finishes['length']}"
            if finishes.get("unknown"):
                finish_label += f" · unknown: {finishes['unknown']}"
            stage = {"before": "native before", "accepted-after": "accepted native changes", "control": "control"}[row["stage"]]
            width = ("C" if measured["width_kind"] == "request concurrency" else "B") + str(measured["width"])
            detail = f"{row['precision']} · {width} · {'MTP' if row['mtp'] else 'AR'}"
            relative = ""
            if row["baseline"]:
                baseline = all_rows[row["baseline"]]
                if baseline["precision"] == row["precision"]:
                    duration_ratio = measured["median_cycle_seconds"] / baseline["measurement"]["median_cycle_seconds"]
                    rate_ratio = measured["requests_per_hour"] / baseline["measurement"]["requests_per_hour"]
                    relative = f"Cycle time {duration_ratio:.2f}×; throughput {rate_ratio:.2f}× vs {baseline['label']}"
                else:
                    relative = f"Cross-precision comparison with {baseline['label']}"
            relative_html = f'<span class="detail">{escaped(relative)}</span>' if relative else ""
            cache = "prompt cache on" if measured["cache_prompt"] else "prompt cache off"
            bar = lambda value, maximum: f'<span class="track" aria-hidden="true"><span style="width:{100 * value / maximum:.4f}%"></span></span>'
            body.append(f'''<tr><th scope="row">{escaped(row['label'])}<span class="detail">{escaped(detail)}</span>{relative_html}
<details class="run-source"><summary>Source and settings</summary><p>{escaped(stage)} · {cache} · {n} measured requests<br><code>{escaped(row['provenance']['file'])}</code><br>SHA256 <code>{row['provenance']['sha256']}</code></p></details></th>
<td data-label="Full cycle"><strong>{measured['median_cycle_seconds']:.2f} s</strong>{bar(measured['median_cycle_seconds'], max_latency)}<span class="detail">{measured['requests_per_cycle']} requests / cycle</span></td>
<td data-label="Throughput"><strong>{measured['requests_per_hour']:,.1f} / h</strong>{bar(measured['requests_per_hour'], max_rate)}<span class="detail" title="{escaped(measured['token_count_convention'])}">{measured['output_tokens_per_second']:,.2f} {escaped(measured['token_rate_label'])}</span></td>
<td data-label="Reference / finish">{escaped(quality_label)}<span class="detail">{escaped(finish_label)}</span></td></tr>''')
        decision = section["precision_decision"]
        choice = f"Chosen format: {decision['chosen_format']}." if decision["chosen_format"] is not None else "Precision decision pending."
        examples, references = [], []
        cells = section["quality_examples"]
        paired_formats = cells and all(cell["before"]["precision"] == "Q4_K_M/F16" and cell["after"]["precision"] == "BF16" for cell in cells)
        for cell in cells:
            before, after = cell["before"], cell["after"]
            display_cell = lambda value: f"<samp>{escaped(value)}</samp>" if value else '<span class="detail">blank</span>'
            examples.append(f'''<tr><th scope="row">{escaped(cell['location'])}</th>
<td data-label="Source">{display_cell(cell['expected'])}</td>
<td data-label="{'Q4 / F16' if paired_formats else 'Before'}">{display_cell(before['text'])}</td>
<td data-label="{'BF16' if paired_formats else 'After'}">{display_cell(after['text'])}</td></tr>''')
            references.append(f'''<li>{escaped(cell['location'])}: {escaped(cell['assessment'])}<br>{escaped(before['label'])} · {escaped(before['precision'])}; {escaped(after['label'])} · {escaped(after['precision'])}<br><code>{escaped(cell['provenance']['file'])}{escaped(cell['provenance']['pointer'])}</code> · SHA256 <code>{cell['provenance']['sha256']}</code></li>''')
        example_html = ""
        if cells:
            is_p3 = all(cell["case_id"] == "p3-triangular-table" for cell in cells)
            title = "Selected p3 cells" if is_p3 else "Selected reviewed cells"
            matched_c1 = is_p3 and all("Same current table crop" in cell["scope"] and "captured at C1" in cell["scope"] for cell in cells)
            scope = ("Same p3 crop and task, reviewed at C1. These selected cells and the partial table metric are not overall accuracy; preprocessing and runtime also differ."
                     if matched_c1 else "These selected reviewed cells are not an overall accuracy score. Their comparison scope and sources are below.")
            if is_p3 and any("diagonal" in cell["location"] and cell["expected"] == "1" and cell["before"]["text"] == "0" and cell["after"]["text"] == "" for cell in cells):
                scope += " Both pipelines still miss the printed diagonal 1."
            sources = "".join(f"<p>{escaped(value)}</p>" for value in dict.fromkeys(cell["source_of_expected"] for cell in cells))
            scopes = "".join(f"<p>{escaped(value)}</p>" for value in dict.fromkeys(cell["scope"] for cell in cells))
            example_html = f'''<h3>{title}</h3><p class="intro">{scope}</p>
<table class="examples"><thead><tr><th scope="col">Location</th><th scope="col">Source</th><th scope="col">{'Q4 / F16' if paired_formats else 'Before'}</th><th scope="col">{'BF16' if paired_formats else 'After'}</th></tr></thead><tbody>{''.join(examples)}</tbody></table>
<details class="cell-sources"><summary>Cell sources and scope</summary>{sources}{scopes}<ul>{''.join(references)}</ul></details>'''
        sections.append(f'''<section id="{model}"><h2>{escaped(section['title'])}</h2><p>{escaped(section['workload'])}</p>
<p class="precision"><strong>{escaped(choice)}</strong> {escaped(decision['reason'])}</p>
<table class="measurements"><thead><tr><th scope="col">Measured run</th><th scope="col">Median full-cycle time ↓</th><th scope="col">Request throughput ↑</th><th scope="col">Reference / finish</th></tr></thead><tbody>{''.join(body)}</tbody></table>{render_case_comparisons(report.get('case_comparisons', []), model)}{example_html}</section>''')
    payload = json.dumps(report, indent=2, allow_nan=False).encode()
    download = base64.b64encode(payload).decode()
    return HTML.replace("@@TITLE@@", escaped(report["title"])).replace("@@SECTIONS@@", "".join(sections)).replace(
        "@@METHOD@@", escaped(report["method"])).replace("@@DOWNLOAD@@", download)

HTML = '''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark"><title>@@TITLE@@</title>
<script>try{const t=localStorage.getItem('granite-report-theme');document.documentElement.classList.toggle('dark',t?t==='dark':matchMedia('(prefers-color-scheme: dark)').matches)}catch(e){document.documentElement.classList.toggle('dark',matchMedia('(prefers-color-scheme: dark)').matches)}</script>
<style>
:root{--bg:#faf9f5;--fg:#20201e;--muted:#595951;--line:#d1cfc5;--track:#e9e6dd;--bar:#788c5d;--focus:#995738;color-scheme:light}
html.dark{--bg:#181818;--fg:#efeee9;--muted:#bcbab2;--line:#494942;--track:#30302c;--bar:#a4b58a;--focus:#dfab87;color-scheme:dark}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 'Helvetica Neue',Helvetica,sans-serif;padding:32px 24px 48px}
main{max-width:1080px;margin:auto}header{display:flex;align-items:baseline;justify-content:space-between;gap:16px;margin-bottom:20px}
h1{font-size:25px;line-height:1.2;font-weight:600;margin:0}h2{font-size:21px;font-weight:600;margin:0 0 8px}p{margin:0 0 16px;max-width:85ch}
h3{font-size:16px;font-weight:600;margin:24px 0 8px}samp{font:14px ui-monospace,Menlo,monospace;white-space:pre-wrap;overflow-wrap:anywhere}.examples th:first-child{width:26%}
section{margin-top:32px}button,a{color:inherit}button{background:transparent;border:1px solid var(--line);padding:6px 10px;border-radius:4px;font:inherit;white-space:nowrap;cursor:pointer}
a{text-underline-offset:3px}button:focus-visible,a:focus-visible,summary:focus-visible{outline:2px solid var(--focus);outline-offset:3px}
.intro,.detail{color:var(--muted)}.intro{max-width:95ch;font-size:14px}.precision{font-size:14px}.detail{display:block;font-size:12px;font-weight:400;margin-top:3px;overflow-wrap:anywhere}
table{width:100%;border-collapse:collapse;table-layout:fixed}thead th{text-align:left;font-size:12px;font-weight:500;padding:8px 12px;border-bottom:1px solid var(--line)}
thead th:first-child{width:32%}thead th:nth-child(2){width:21%}thead th:nth-child(3){width:23%}tbody th,td{padding:12px;vertical-align:top;text-align:left;font-weight:400}tbody th{font-weight:600}.measurements tbody tr,.examples tbody tr,.case-latencies tbody tr{border-bottom:1px solid var(--line)}
.case-latencies thead th:first-child{width:45%}.case-latencies thead th:nth-child(2){width:25%}.case-latencies thead th:nth-child(3){width:30%}
td strong{font-size:17px;font-weight:500;font-variant-numeric:tabular-nums}.track{display:block;height:7px;background:var(--track);margin-top:8px}.track span{display:block;height:100%;background:var(--bar)}
.run-source{margin-top:6px;font-size:11px;font-weight:400}.run-source p{margin:8px 0}.run-source summary,.cell-sources summary{color:var(--muted)}.run-source,.cell-sources{overflow-wrap:anywhere}.cell-sources{font-size:12px}.cell-sources li{margin:8px 0}code{font:11px ui-monospace,Menlo,monospace}
footer{margin-top:32px;border-top:1px solid var(--line);padding-top:16px;font-size:13px}details{margin-top:12px}summary{cursor:pointer}details p{white-space:pre-line;margin-top:10px}
@media(max-width:680px){body{padding:24px 16px 32px}h1{font-size:22px}header{align-items:flex-start}thead{position:absolute;width:1px;height:1px;overflow:hidden;clip-path:inset(50%)}table,tbody{display:block}tr{display:grid;grid-template-columns:1fr 1fr;gap:0 16px}tbody th{grid-column:1/-1;padding:12px 0 4px}.examples th:first-child{width:auto}td{padding:8px 0 6px}td:before{content:attr(data-label);display:block;color:var(--muted);font-size:12px;margin-bottom:3px}td:last-child{grid-column:1/-1}.run-source{margin-bottom:4px}}
@media print{body{padding:0;background:white;color:black}button{display:none}.track{print-color-adjust:exact}details{display:block}section{break-inside:avoid}}
</style></head><body><main><header><h1>@@TITLE@@</h1><button id="theme" type="button" aria-pressed="false">Dark mode</button></header>
<p class="intro">Complete request cycles; loading and warmup excluded. C = concurrent requests; B = static batch. Reference matches measure fidelity, not extraction accuracy.</p>
<p class="intro"><strong>Precision:</strong> BF16 retains original 16-bit weights. Loom uses mixed Q4 language weights with an F16 projector. Different precision and preprocessing make this a quality/speed tradeoff. Selected-cell checks are partial, not overall accuracy percentages.</p>
@@SECTIONS@@
<footer><a download="granite-benchmark-measurements.json" href="data:application/json;base64,@@DOWNLOAD@@">Download measurements + provenance (JSON)</a>
<details><summary>Method and source artifacts</summary><p>@@METHOD@@</p><p>Cycle time is the median across repetitions of the sum of all measured group spans. The separate per-request median is retained in JSON; a static batch's shared span applies to each member and is not divided by batch size. Throughput is total measured requests divided by the summed measured group spans, never an average of per-row token rates. Gufo API completion counts exclude terminating EOS; legacy raw generated-ID counts include it. Other server token conventions remain explicit in JSON. Counts are not silently normalized, and a one-token-per-request convention difference is not engine speed. Bars share a zero origin within each model. HTTP stop reasons and direct EOS tokens remain distinct in the download. Unknown completion is not qualified EOS. Output hashes establish text equality; only an explicit ID check establishes token equality. These are fidelity checks against the BF16 teacher, not semantic accuracy scores. Source artifact names and full SHA256 digests are retained in the download. Only selected reviewed cells are included; full images, prompts, output text and token sequences remain private. Relative factors require the same explicit comparison group, corpus hash/order, output limit, cache, width, width kind and precision. Cross-precision rows have no engine-speedup factor.</p></details></footer>
<script>const b=document.getElementById('theme');function label(){const d=document.documentElement.classList.contains('dark');b.setAttribute('aria-pressed',String(d));b.textContent=d?'Light mode':'Dark mode'}label();b.addEventListener('click',()=>{document.documentElement.classList.toggle('dark');try{localStorage.setItem('granite-report-theme',document.documentElement.classList.contains('dark')?'dark':'light')}catch(e){}label()});</script>
</main></body></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="granite.benchmark-report.v1 JSON; artifact paths are relative to it")
    parser.add_argument("--output", type=Path, help="new self-contained HTML file (never overwritten)")
    parser.add_argument("--check", action="store_true", help="validate artifacts and comparisons without writing HTML")
    args = parser.parse_args()
    try:
        report = prepare(read_json(args.manifest), args.manifest.parent)
        if args.check:
            print(f"Validated {sum(len(s['candidates']) for s in report['models'].values())} measured candidates; no HTML written.")
            return 0
        require(args.output is not None, "--output or --check is required")
        require(not args.output.exists(), f"refusing existing output: {args.output}")
        document = render(report)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as target:
            target.write(document)
    except (ValueError, KeyError, IndexError, TypeError, OSError) as error:
        parser.exit(2, f"report: {error}\n")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
