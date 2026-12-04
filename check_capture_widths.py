"""CPU-only group-selection regression; no response or benchmark artifacts."""
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
path = Path('/tmp/gufo-loom-comparison-evidence/run_loom_pages.py')
source = path.read_text()
tree = ast.parse(source)
main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
request_try = next(n for n in main.body if isinstance(n, ast.Try) and n.finalbody)
changed = next(n for n in request_try.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'changed' for t in n.targets))
loop = next(n for n in request_try.body if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == 'width')
# Explicitly inspected bounded planning prefix: width selection, first changed
# group, and source case slicing only. No capture body, file or HTTP operations.
prefix = loop.body[:4]
assert [n.targets[0].id for n in prefix[:3]] == ['width_changed', 'group_index', 'cases']
assert isinstance(prefix[3], ast.Assert)
selected_loop = ast.For(target=loop.target, iter=loop.iter, body=prefix + ast.parse("selected.append((width, group_index, [case['id'] for case in cases]))").body, orelse=[])
code = compile(ast.fix_missing_locations(ast.Module(body=[changed, selected_loop], type_ignores=[])), str(path) + ':capture-planning', 'exec')
class InputManifest:
    def __truediv__(self, path):
        assert path == 'manifest-matched-eight.json'
        return self
    def read_text(self):
        return json.dumps([{'id': 'case-' + str(i)} for i in range(8)])
observations = [{'concurrency': 1, 'group': 2, 'matches_captured_c1': False},
                {'concurrency': 2, 'group': 1, 'matches_captured_c1': False},
                {'concurrency': 4, 'group': 0, 'matches_captured_c1': False},
                {'concurrency': 8, 'group': 0, 'matches_captured_c1': False},
                {'concurrency': 8, 'group': 0, 'matches_captured_c1': False}]
results = []
for mode, matches, expected in [('performance', observations, [(2, 1, ['case-2', 'case-3']), (4, 0, ['case-0', 'case-1', 'case-2', 'case-3']), (8, 0, ['case-' + str(i) for i in range(8)])]),
                                ('memory', observations, []),
                                ('performance', [r | {'matches_captured_c1': True} for r in observations], []),
                                ('performance', [r | {'matches_captured_c1': None} for r in observations], [])]:
    scope = {'args': SimpleNamespace(mode=mode), 'record': {'timed_p3_hash_comparisons': matches}, 'CORPUS': InputManifest(), 'json': json, 'selected': []}
    exec(code, scope)
    assert scope['selected'] == expected
    results.append({'mode': mode, 'matched_state': matches[0]['matches_captured_c1'], 'captured_widths': [v[0] for v in scope['selected']], 'status': 'pass'})
record = {'schema': 'granite.loom-capture-width-cpu-check.v1', 'scope': 'Actual inspected group-selection prefix only; synthetic IDs stay in memory; no process, HTTP, outputs, HTML or benchmark artifact', 'driver_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'checks': results, 'status': 'pass'}
Path('/tmp/gufo-loom-comparison-evidence/capture-width-cpu-check.json').write_text(json.dumps(record, indent=2) + '\n')
print('PASS: C2/C4/C8 exact-group selection, one capture per width, no transfer for equal/unknown hashes, no memory capture')
