"""Pure parser regression: synthetic inputs stay in memory; no HTML/measurement output."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

renderer = Path('/tmp/gufo-ibm-extensions/tools/render_benchmark_report.py')
spec = importlib.util.spec_from_file_location('report_completeness', renderer)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
inputs = [{'id': f'case-{i}', 'expected_output_sha256': '0' * 64, 'expected_finish': 'eos'} for i in range(8)]
rows = [{'case_id': item['id'], 'wall_ms': 1000, 'wall_seconds': 1.0, 'completion_tokens': 2,
         'output_tokens': 2, 'completion_sha256': '0' * 64, 'reference_output_match': True,
         'reference_ids_match': True, 'verified_complete_page': True, 'finish_reason': 'stop',
         'finish': 'eos', 'actual_eos_token_id': 999, 'quality': 'exact_ids'} for item in inputs]
groups = [{'repetition': repetition, 'concurrency': 4, 'warmup': False, 'wall_seconds': 1.0,
           'seconds_end_to_end': 1.0, 'requests': copy.deepcopy(rows[start:start + 4])}
          for repetition in range(2) for start in [0, 4]]
base = {'status': 'complete', 'precision': 'BF16', 'corpus_sha256': '1' * 64,
        'input_manifest_sha256': '1' * 64, 'inputs': inputs,
        'settings': {'repetitions': 2, 'max_tokens': 10, 'concurrency': [4], 'batch': 4,
                     'cache_prompt': False, 'width': 4, 'width_kind': 'request concurrency',
                     'token_count_convention': 'synthetic parser fixture; no measured inference'}}
results = []
for schema in ['granite.page-benchmark.v1', 'granite.legacy-docling-benchmark.v1', 'granite.measured-page-benchmark.v1']:
    source = copy.deepcopy(base)
    source.update(schema=schema, origin='local-measured', scope='end-to-end-pages')
    group_key = 'batches' if schema == 'granite.legacy-docling-benchmark.v1' else 'rounds'
    source[group_key] = copy.deepcopy(groups)
    candidate = {'model': 'docling-2b', 'runtime': 'native-gufo', 'width': 4, 'precision': 'BF16'}
    extracted = module.extract(source, candidate)
    assert extracted['requests_per_cycle'] == 8
    assert extracted['input_case_order'] == [item['id'] for item in inputs]
    results.append({'schema': schema, 'check': 'complete independent input order', 'result': 'pass'})
    def reject(name, change):
        altered = copy.deepcopy(source)
        change(altered)
        try:
            module.extract(altered, candidate)
        except ValueError as error:
            results.append({'schema': schema, 'check': name, 'result': 'rejected as required', 'error': str(error)})
        else:
            raise AssertionError(schema + ' accepted ' + name)
    reject('consistent partial cycle in every repetition', lambda data: data.update({group_key: [g for g in data[group_key] if g['requests'][0]['case_id'] == 'case-0']}))
    reject('partial declared-width group', lambda data: data[group_key][0]['requests'].pop())
    reject('complete but reversed cycle order', lambda data: data[group_key].reverse())
    reject('missing independent input metadata', lambda data: data.pop('inputs'))
    reject('nondivisible input count requiring implicit padding', lambda data: data['inputs'].pop())
    reject('duplicate input ID used as implicit padding', lambda data: data['inputs'][-1].update(id='case-0'))
    reject('explicitly unqualified top-level timing', lambda data: data.update(timing_qualified=False))
    reject('explicitly unqualified fingerprint timing', lambda data: data.update(fingerprint={'timing_qualified': False}))
    reject('precision label mismatch', lambda data: data.update(precision='F16'))
record = {'schema': 'granite.report-completeness-regression.v1',
          'scope': 'CPU parser-only synthetic regression; fixture data stays in memory; no inference, HTML or benchmark artifact',
          'renderer_sha256': hashlib.sha256(renderer.read_bytes()).hexdigest(),
          'checks': results, 'status': 'pass'}
Path('/tmp/gufo-loom-comparison-evidence/report-completeness-regression.json').write_text(json.dumps(record, indent=2) + '\n')
print('PASS:', len(results), 'parser checks across three schemas; no benchmark artifact or HTML written')
