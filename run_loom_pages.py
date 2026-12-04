"""One-off native Server orchestration; full captures remain private.

Run only under runtime-test with an explicit team GPU lease. Performance and
250ms HIP memory diagnostics are separate invocations. No retries are added.
"""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import signal
import time
import sys
import threading
import urllib.request

HARNESS = Path('/tmp/gufo-serving-finish-reason')
ROOT = Path('/tmp/gufo-loom-comparison-evidence')
CORPUS = Path('/tmp/gufo-ibm-benchmark-corpus-vision')
GUFO = '/nix/store/4c13dnf85l58r2khlydixvgav1pc18j4-gufo-0.39.0/bin/gufo'
MODEL = 'ibm-granite/granite-vision-5.0-4b'
PINNED = {
    'tools/gufo/serving_bench.py': '6e85eec69a7aa6852472a79f7ddad0ae7505171a47fbbe0bc6518e31294db623',
    'tools/gufo/model_bench/servers.py': '29f08c51bd4d5324aed59efe86a6f2c267285d9fc61c61c6214b6f2d0890ee22',
    'tools/gufo/model_bench/llm.py': 'a18ea7fddff9ba356ff6a2c97dc99c765b1906357e8d50b4c501683ea86b1ecc',
}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', required=True, choices=['standalone-loom-0.3', 'standalone-loom-0.2', 'gufo-loom-0.2'])
    parser.add_argument('--mode', required=True, choices=['performance', 'memory'])
    parser.add_argument('--fingerprint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='new absent private evidence directory')
    parser.add_argument('--quality-reference', type=Path, help='same-runtime C1 full-capture report; unknown if absent')
    parser.add_argument('--concurrency', help='performance default1,2,4; separate memory diagnostic default4')
    parser.add_argument('--repetitions', type=int)
    parser.add_argument('--warmup', type=int)
    parser.add_argument('--startup-timeout', type=float, default=180)
    args = parser.parse_args()
    for path, digest in PINNED.items():
        if sha(HARNESS / path) != digest:
            raise SystemExit('pinned native helper changed: ' + path)
    args.out.mkdir(parents=True, exist_ok=False, mode=0o700)
    sys.path.insert(0, str(HARNESS / 'tools'))
    from gufo.model_bench.servers import Server, HipMemory
    from gufo.model_bench.llm import MemoryPoller
    from gufo.serving_bench import benchmark_sampling, _completion_sha256, _run_workers
    profile = 'gufo' if args.runtime == 'gufo-loom-0.2' else 'openai'
    server = Server([], '/health' if profile == 'gufo' else ('/readyz' if args.runtime.endswith('0.2') else '/ready'), args.out / 'server.log')
    if profile == 'gufo':
        server.command = [GUFO, 'serve', 'llm', '--model', '/tmp/gufo-loom-package-v0.2.0',
                          '--served-model-name', MODEL, '--host', '127.0.0.1', '--port', str(server.port),
                          '--sessions', '4', '--context', '32768', '--cache-ram-bytes', 'off',
                          '--speculative', 'off', '--max-tokens', '16384', '--temperature', '0']
    else:
        version = '0.3' if args.runtime.endswith('0.3') else '0.2'
        binary = '/nix/store/hmi8j6qs0hdzxzkldmbpm2yvjf68pydm-hrx-loom-0.3.0/lib/hrx-loom/loom-serve' if version == '0.3' else '/tmp/gufo-loom-reference-0.2/bin/loom-serve'
        server.command = [binary, '--model=' + str(ROOT / ('loom-' + version + '-cache-off.deployment.json')),
                          '--device=amdgpu://?completion_spin_ns=4294967295', '--pool_backing=fixed',
                          '--parameter_mode=' + ('file' if version == '0.3' else 'preload'),
                          '--listen=127.0.0.1:' + str(server.port)]
    quality = None
    if args.quality_reference:
        data = json.loads(args.quality_reference.read_text())
        expected_package = '83ee802d8f43ee5babdaed291d6781d9cc3babe1' if args.runtime.endswith('0.3') else '85b5ca75467b8a16bac404c35c9c11793e4f6e26'
        if data['package_revision'] != expected_package:
            raise SystemExit('quality reference package differs from runtime control')
        if args.runtime.endswith('0.3'):
            if data['runtime'] != 'Loom0.3.0 e2c41a720363911c04606ce0f4417e2d55630352':
                raise SystemExit('quality reference runtime differs')
        elif data.get('runtime_id') != args.runtime:
            raise SystemExit('quality reference must identify this exact SDK0.2 host')
        row = next(r for r in data['observations'] if r['case_id'] == 'p3-triangular-table')
        if not (data['status'] == 'pass' and row['capture_matches_native_harness'] and row['capture_finish_reason'] == 'stop'):
            raise SystemExit('C1 quality reference is not complete/hash-qualified')
        quality = {'scope': 'C1 only; transfer its cell score only when exact timed p3 output hash matches',
                   'reference': str(args.quality_reference), 'reference_sha256': sha(args.quality_reference),
                   'completion_sha256': row['capture_sha256'], 'quality': {name: {'nonempty_gold_cells': value['nonempty_gold_cells'], 'error_count': value['error_count'], 'errors_on_nonempty_gold': sum(bool(e['expected_normalized']) for e in value['errors']), 'errors_on_gold_blanks': sum(not e['expected_normalized'] for e in value['errors'])} for name, value in row['quality'].items()}}
    fingerprint = json.loads(args.fingerprint.read_text())
    if args.mode == 'memory':
        fingerprint['timing_qualified'] = False
    fingerprint['loom_control'] = {
        'id': args.runtime, 'actual_server_command': server.command,
        'source_fingerprint_sha256': sha(args.fingerprint),
        'reference_controls_sha256': sha(ROOT / 'controls.json'),
        'sessions': 4, 'context_tokens_per_gufo_session': 32768,
        'total_context_pool_tokens': 131072,
        'logical_http_concurrency_is_not_physical_width': True,
    }
    fingerprint['targeted_cell_evidence'] = quality or {'scope': 'no same-runtime C1 capture; no cell score transferred'}
    fp = args.out / 'fingerprint.json'
    fp.write_text(json.dumps(fingerprint, indent=2) + '\n')
    raw_fp = args.out / 'fingerprint.raw.json'
    raw_fp.write_text(json.dumps(fingerprint | {
        'timing_qualified': False,
        'qualification_note': 'Child observations only; parent server lifecycle has not qualified this report.'
    }, indent=2) + '\n')
    request_report = args.out / 'pages.raw.json'
    final_report = args.out / 'pages.json'
    command = [sys.executable, '/tmp/gufo-ibm-extensions/tools/benchmark_pages.py',
               '--gufo-checkout', str(HARNESS), '--base-url', server.base_url, '--model', MODEL,
               '--runtime-label', args.runtime, '--precision', 'Q4_K_M/F16',
               '--manifest', str(CORPUS / 'manifest-matched-eight.json'), '--fingerprint', str(raw_fp),
               '--endpoint-profile', profile, '--concurrency', args.concurrency or ('4' if args.mode == 'memory' else '1,2,4'),
               '--max-tokens', '16384', '--repetitions', str(args.repetitions if args.repetitions is not None else (1 if args.mode == 'memory' else 3)),
               '--warmup', str(args.warmup if args.warmup is not None else (0 if args.mode == 'memory' else 1)),
               '--out', str(request_report)]
    record = {'schema': 'granite.loom-native-run.v1', 'status': 'starting', 'runtime': args.runtime, 'mode': args.mode, 'precision': 'Q4_K_M/F16',
              'server_command': server.command, 'benchmark_command': command, 'helper_sha256': PINNED,
              'driver_sha256': sha(Path(__file__)),
              'raw_request_report': str(request_report), 'qualified_request_report': str(final_report),
              'memory_scope': 'device-global HIP total-minus-free GiB; separate diagnostic only; no RSS/weight-byte sum',
              'targeted_cell_evidence': quality, 'timed_p3_hash_comparisons': [],
              'conditional_c2_captures': [], 'conditional_c4_captures': [], 'conditional_c8_captures': []}
    if args.mode == 'memory':
        record['timing_qualified'] = False
    def save():
        (args.out / 'run.json').write_text(json.dumps(record, indent=2) + '\n')
    hip = None
    if args.mode == 'memory':
        hip = HipMemory.for_binary(Path(GUFO))
        if hip is None:
            raise SystemExit('native HipMemory cannot resolve the pinned Gufo HIP library')
        record['memory'] = {'idle_before_server_gib': hip.used_gib(), 'library': str(hip.library), 'sampling_ms': 250,
                            'timing_qualified': False, 'scope': 'requires no other GPU jobs; external lease preflight is recorded by parent; peak only during matched diagnostic requests'}
    save()
    try:
        model_start = time.perf_counter()
        server.start(timeout=args.startup_timeout)
        record['process_or_health_ready_seconds'] = server.ready_seconds
        if args.runtime == 'standalone-loom-0.2':
            sys.path.insert(0, str(ROOT))
            from hrx02_native_wait import wait_status
            from urllib.parse import urlparse
            def readiness_timeout(signum, frame):
                raise TimeoutError('native Loom model registration did not finish in the configured startup deadline')
            previous_alarm = signal.signal(signal.SIGALRM, readiness_timeout)
            signal.alarm(max(1, int(args.startup_timeout)))
            try:
                wait_status(urlparse(server.base_url), model=MODEL, phase='idle')
            finally:
                signal.alarm(0)
                signal.signal(signal.SIGALRM, previous_alarm)
        if profile == 'openai':
            with urllib.request.urlopen(server.base_url + '/v1/status', timeout=10) as response:
                registration = json.load(response)
            (args.out / 'native-registration-status.json').write_text(json.dumps(registration, indent=2) + '\n')
            own = [entry for entry in registration['data'] if entry.get('id') == MODEL]
            if len(own) != 1 or own[0].get('loom', {}).get('registration') != 'ready' or own[0].get('loom', {}).get('error'):
                raise RuntimeError('native registration is not ready: ' + json.dumps(own))
            record['native_registration_ready'] = True
        record['model_registration_ready_seconds'] = time.perf_counter() - model_start
        if hip is None:
            subprocess.run(command, check=True)
        else:
            record['memory']['ready_before_requests_gib'] = hip.used_gib()
            with MemoryPoller(hip) as poller:
                subprocess.run(command, check=True)
            record['memory']['peak_during_requests_gib'] = poller.peak
        pages = json.loads(request_report.read_text())
        for round_ in pages['rounds']:
            if round_['warmup']:
                continue
            for request in round_['requests']:
                if request['case_id'] == 'p3-triangular-table':
                    record['timed_p3_hash_comparisons'].append({'concurrency': round_['concurrency'], 'repetition': round_['repetition'],
                        'group': round_['group'], 'completion_sha256': request['completion_sha256'],
                        'matches_captured_c1': None if quality is None else request['completion_sha256'] == quality['completion_sha256']})
        # A native nonstream capture retains the exact changed logical group.
        # Prepare every fallible input/body before entering native _run_workers;
        # its gate guard handles caller interruption, not worker preparation.
        changed = [r for r in record['timed_p3_hash_comparisons']
                   if args.mode == 'performance' and r['concurrency'] > 1 and r['matches_captured_c1'] is False]
        for width in sorted({r['concurrency'] for r in changed}):
            width_changed = [r for r in changed if r['concurrency'] == width]
            group_index = width_changed[0]['group']
            cases = json.loads((CORPUS / 'manifest-matched-eight.json').read_text())[group_index * width:group_index * width + width]
            assert len(cases) == width
            gate = threading.Barrier(width + 1)
            capture_dir = args.out / ('private-c' + str(width) + '-full-capture')
            capture_dir.mkdir(mode=0o700)
            prepared = []
            for index, case in enumerate(cases):
                image_path = CORPUS / case['image']
                image_bytes = image_path.read_bytes()
                assert hashlib.sha256(image_bytes).hexdigest() == case['image_sha256']
                messages = [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(image_bytes).decode()}}, {'type': 'text', 'text': case['prompt']}]}]
                body = {'model': MODEL, 'messages': messages, 'max_tokens': 16384, 'cache_prompt': False, 'stream': False, **benchmark_sampling(0, profile)}
                request = urllib.request.Request(server.base_url + '/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json', 'X-Client-ID': 'granite-c' + str(width) + '-r' + str(width_changed[0]['repetition']) + '-g' + str(group_index) + '-i' + str(index) + '-w0'})
                prepared.append((case, request))
            def capture(index):
                case, request = prepared[index]
                gate.wait()
                with urllib.request.urlopen(request, timeout=600) as response:
                    full = json.load(response)
                choice = full['choices'][0]
                message = choice['message']
                assert not (message.get('reasoning') or message.get('reasoning_content'))
                text = message.get('content') or ''
                digest = _completion_sha256([], [text])
                path = capture_dir / (case['id'] + '.json')
                path.write_text(json.dumps(full, indent=2) + '\n')
                result = {'case_id': case['id'], 'image_sha256': case['image_sha256'], 'completion_sha256': digest, 'finish_reason': choice.get('finish_reason'),
                          'capture_sha256': sha(path), 'capture_file': str(path), 'request_stream': False, 'concurrency': width}
                if case['id'] == 'p3-triangular-table' and choice.get('finish_reason') == 'stop':
                    result['matches_changed_timed_outputs'] = [r for r in width_changed if r['completion_sha256'] == digest]
                    sys.path.insert(0, '/tmp/gufo-ibm-cell-quality')
                    import score
                    raw_total, raw_errors = score.score('p3', text)
                    rows = score.table_rows(text)
                    assert all(not any(ch in cell for ch in '|\r\n') for row in rows for cell in row)
                    projected = '\n'.join('| ' + ' | '.join(row) + ' |' for row in rows)
                    total, errors = score.score('p3', projected)
                    assert total == raw_total
                    result['captured_output_quality'] = {'scope': 'this captured C' + str(width) + ' output only; attach to timed observations only through equal hashes',
                        'representation': 'cell-preserving HTML-to-GFM projection, identical to reviewed C1 path; unchanged gold/scorer; no columns or values removed',
                        'projected_sha256': hashlib.sha256(projected.encode()).hexdigest(),
                        'nonempty_gold_cells': total, 'discrepancies': len(errors), 'filled_gold_blanks': sum(not e[2] for e in errors),
                        'raw_representation_diagnostic': {'discrepancies': len(raw_errors)}}
                return result
            record['conditional_c' + str(width) + '_captures'] = list(_run_workers(capture, width, gate))
        record['status'] = 'requests-complete; server lifecycle pending'
        record['raw_request_report_sha256'] = sha(request_report)
        save()
    except BaseException as error:
        record['status'] = 'failed'
        record['error'] = repr(error)
        save()
        raise
    finally:
        process = server.process
        before_stop = None if process is None else process.poll()
        lifecycle = {
            'native_server_sha256': PINNED['tools/gufo/model_bench/servers.py'],
            'pid': None if process is None else process.pid,
            'pre_stop_returncode': before_stop,
            'alive_before_owned_stop': process is not None and before_stop is None,
            'native_start_failure_returncode': server.failure_exit_code,
            'owned_termination_requested': process is not None and before_stop is None,
            'termination_intent': 'Pinned native Server.stop(): SIGTERM to its own POSIX process group',
            'requested_signal': 'SIGTERM' if process is not None and before_stop is None else None,
            'allowed_final_returncodes': [0],
            'source_contract': 'Gufo 0.39 and pinned Loom 0.2/0.3 handle termination and return 0 after successful cleanup; early exit, signal death and SIGKILL timeout are failures',
        }
        record['server_lifecycle'] = lifecycle
        save()
        stopped_at = time.perf_counter()
        try:
            server.stop()
        except BaseException as error:
            lifecycle['stop_error'] = repr(error)
            raise
        finally:
            lifecycle['stop_seconds'] = time.perf_counter() - stopped_at
            lifecycle['final_returncode'] = None if process is None else process.poll()
            lifecycle['pass'] = (lifecycle['alive_before_owned_stop'] and
                                 lifecycle['final_returncode'] == 0 and 'stop_error' not in lifecycle)
            if not lifecycle['pass']:
                record['status'] = 'failed'
                record['lifecycle_error'] = 'Server was not alive before owned termination or did not drain and exit0'
            save()
    if not lifecycle['pass']:
        raise RuntimeError(record['lifecycle_error'])
    try:
        if pages.get('status') != 'complete' or pages.get('errors') or pages.get('error'):
            raise RuntimeError('Child request report is not complete and error-free')
        fingerprint['server_lifecycle'] = lifecycle
        fp.write_text(json.dumps(fingerprint, indent=2) + '\n')
        qualified = pages | {'fingerprint': fingerprint, 'server_lifecycle': lifecycle,
                             'raw_request_report_sha256': sha(request_report)}
        document = json.dumps(qualified, indent=2, allow_nan=False) + '\n'
        with final_report.open('x', encoding='utf-8') as output:
            output.write(document)
        record['request_report_sha256'] = sha(final_report)
        record['status'] = 'complete'
        save()
    except BaseException as error:
        record['status'] = 'failed'
        record['error'] = repr(error)
        save()
        raise

if __name__ == '__main__':
    main()
