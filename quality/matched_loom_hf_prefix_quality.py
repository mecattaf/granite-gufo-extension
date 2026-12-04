"""Private complete-output capture and native harness hash check; no speed claim."""
import base64
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, '/tmp/gufo-serving-finish-reason/tools')
from gufo.model_bench.servers import Server
from gufo.serving_bench import benchmark_sampling, run_request, _completion_sha256
import score

ROOT = Path('/tmp/gufo-ibm-cell-quality')
OUT = ROOT / 'matched-loom-0.3-hf-prefix'
OUT.mkdir(exist_ok=True)
CORPUS = Path('/tmp/gufo-ibm-benchmark-corpus-vision')
CASES = json.loads((CORPUS / 'manifest-matched-eight.json').read_text())[:5]
MODEL = 'ibm-granite/granite-vision-5.0-4b'
report = {
    'schema': 'granite.matched-loom-quality.v1',
    'control': 'exact official Q4 package except eight user-prefix spaces removed from control.loom rodata',
    'prefix_only_experiment': json.loads(Path('/tmp/gufo-loom-package-p3-hf-prefix-v0.3.0/EXPERIMENT.json').read_text()),
    'status': 'running',
    'scope': 'same image bytes and user prompt as pinned BF16 teacher; different language precision, projector precision, image kernels and runtime; no isolated quantization claim',
    'timing_qualified': False,
    'runtime': 'Loom0.3.0 e2c41a720363911c04606ce0f4417e2d55630352',
    'package_revision': '83ee802d8f43ee5babdaed291d6781d9cc3babe1',
    'base_revision': '3f336654d2c97e104c69039dbaa86aad50754069',
    'precision': 'Q4_K_M language + F16 projector',
    'parameter_mode': 'native0.3 file default; buffered reads populate native runtime parameter residency; direct is uncached file IO, not preload',
    'harness_sha256': hashlib.sha256(Path('/tmp/gufo-serving-finish-reason/tools/gufo/serving_bench.py').read_bytes()).hexdigest(),
    'observations': [],
}
def save():
    (OUT / 'report.json').write_text(json.dumps(report, indent=2) + '\n')

def quality(key, text):
    rows = score.table_rows(text)
    result = {}
    variants = {'raw': text}
    if '<tr' in text.lower():
        assert all(not any(ch in cell for ch in '|\r\n') for row in rows for cell in row)
        variants['all_cells_gfm_projection'] = '\n'.join('| ' + ' | '.join(row) + ' |' for row in rows)
    for name, rendered in variants.items():
        total, errors = score.score(key, rendered)
        result[name] = {'nonempty_gold_cells': total, 'error_count': len(errors), 'errors': [{'gold_row': r, 'gold_column': c, 'expected_normalized': a, 'observed_normalized': b} for r, c, a, b in errors]}
    return result

save()
server = Server([], '/ready', OUT / 'server.log')
server.command = [
    '/nix/store/hmi8j6qs0hdzxzkldmbpm2yvjf68pydm-hrx-loom-0.3.0/lib/hrx-loom/loom-serve',
    '--model=/tmp/gufo-ibm-cell-quality/loom-0.3-hf-prefix.deployment.json',
    '--device=amdgpu://?completion_spin_ns=4294967295',
    '--pool_backing=fixed', '--parameter_mode=file',
    '--listen=127.0.0.1:' + str(server.port),
]
report['command'] = server.command
try:
    with server:
        report['ready_seconds'] = server.ready_seconds
        for index in [2]:
            case = CASES[index]
            key = 'p' + str(index + 1)
            path = CORPUS / case['image']
            data = path.read_bytes()
            assert hashlib.sha256(data).hexdigest() == case['image_sha256']
            messages = [{'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(data).decode()}},
                {'type': 'text', 'text': case['prompt']},
            ]}]
            body = {'model': MODEL, 'messages': messages, 'max_tokens': 16384, 'cache_prompt': False, 'stream': False, **benchmark_sampling(0, 'openai')}
            req = urllib.request.Request(server.base_url + '/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(req, timeout=180) as response:
                full = json.load(response)
            raw = json.dumps(full, indent=2) + '\n'
            (OUT / (key + '-full-response.json')).write_text(raw)
            choice = full['choices'][0]
            text = choice['message'].get('content') or ''
            reasoning = choice['message'].get('reasoning_content') or choice['message'].get('reasoning')
            assert not reasoning, 'unexpected reasoning needs explicit digest treatment'
            digest = _completion_sha256([], [text])
            (OUT / (key + '-full-output.txt')).write_text(text)
            row = {'page': key, 'case_id': case['source_case_id'], 'image_sha256': case['image_sha256'], 'prompt_sha256': hashlib.sha256(case['prompt'].encode()).hexdigest(), 'capture_finish_reason': choice.get('finish_reason'), 'capture_usage': full.get('usage'), 'capture_sha256': digest, 'capture_file': str(OUT / (key + '-full-output.txt')), 'capture_json_sha256': hashlib.sha256(raw.encode()).hexdigest(), 'quality': quality(key, text)}
            report['observations'].append(row)
            save()
            print(json.dumps({'stage': 'capture', 'page': key, 'finish': row['capture_finish_reason'], 'usage': row['capture_usage'], 'quality': {k: v['error_count'] for k, v in row['quality'].items()}}), flush=True)
            assert row['capture_finish_reason'] == 'stop'
            assert row['capture_usage']['prompt_tokens'] == len(json.loads(Path(case['reference_json']).read_text())['input_ids'])
            obs = run_request(base_url=server.base_url, model=MODEL, prompt='', messages=messages, max_tokens=16384, temperature=0, timeout_seconds=180, client_id='matched-granite-quality', concurrency=1, repetition=0, request_index=index, case_id=case['source_case_id'], endpoint_profile='openai', cache_prompt=False)
            row['native_harness_observation'] = obs.public()
            row['capture_matches_native_harness'] = obs.completion_sha256 == digest and obs.finish_reason == 'stop'
            save()
            print(json.dumps({'stage': 'native-harness-check', 'page': key, 'hash_match': row['capture_matches_native_harness'], 'completion_tokens': obs.completion_tokens, 'finish': obs.finish_reason}), flush=True)
            assert row['capture_matches_native_harness']
    report['status'] = 'pass'
    save()
except BaseException as e:
    report['status'] = 'failed'
    report['error'] = repr(e)
    save()
    raise
