"""CPU-only actual finalizer-block regression, with no process or server launch."""
import ast
import hashlib
import json
from pathlib import Path
import time

path = Path('/tmp/gufo-loom-comparison-evidence/run_loom_pages.py')
source = path.read_text()
tree = ast.parse(source)
main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'main')
blocks = [node for node in main.body if isinstance(node, ast.Try) and node.finalbody and
          any(isinstance(item, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'lifecycle' for target in item.targets) for item in node.finalbody)]
assert len(blocks) == 1
block = blocks[0]
# Execute only the explicitly identified and inspected finalizer body, never main.
# All server/process objects below are in-memory fixtures; no Popen/socket is used.
function = ast.FunctionDef(name='finalize', args=ast.arguments(posonlyargs=[], args=[ast.arg(arg='server'), ast.arg(arg='record')], kwonlyargs=[], kw_defaults=[], defaults=[]), body=block.finalbody + [ast.Return(value=ast.Name(id='lifecycle', ctx=ast.Load()))], decorator_list=[])
namespace = {'PINNED': {'tools/gufo/model_bench/servers.py': 'fixture'}, 'time': time, 'save': lambda: None}
exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), str(path) + ':inspected-finalizer', 'exec'), namespace)
class Process:
    pid = 123
    def __init__(self, value): self.value = value
    def poll(self): return self.value
class Fixture:
    failure_exit_code = None
    def __init__(self, before, after, *, absent=False, raises=False):
        self.process = None if absent else Process(before)
        self.after, self.raises, self.calls = after, raises, 0
    def stop(self):
        self.calls += 1
        if self.process is not None: self.process.value = self.after
        if self.raises: raise RuntimeError('fixture stop failure')
results = []
for name, before, after, absent, raises, expected in [
    ('owned graceful exit', None, 0, False, False, True),
    ('early successful death', 0, 0, False, False, False),
    ('early crash', -11, -11, False, False, False),
    ('unhandled SIGTERM', None, -15, False, False, False),
    ('SIGKILL timeout', None, -9, False, False, False),
    ('cleanup error exit', None, 1, False, False, False),
    ('no process started', None, None, True, False, False),
    ('process still alive', None, None, False, False, False),
    ('native stop raised', None, 0, False, True, False),
]:
    fixture = Fixture(before, after, absent=absent, raises=raises)
    record = {'status': 'requests-complete; server lifecycle pending'}
    try:
        namespace['finalize'](fixture, record)
    except RuntimeError:
        assert raises
    lifecycle = record['server_lifecycle']
    assert lifecycle['pass'] is expected and fixture.calls == 1
    assert lifecycle['final_returncode'] == after
    assert lifecycle['owned_termination_requested'] is (not absent and before is None)
    assert expected or record['status'] == 'failed'
    results.append({'scenario': name, 'qualified': lifecycle['pass'], 'expected_qualification': expected, 'single_native_stop_call': True})
record = {'schema': 'granite.loom-lifecycle-cpu-regression.v1', 'scope': 'nine in-memory fixtures executing the inspected actual finalizer block; no service, process, GPU or benchmark artifacts', 'driver_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'inspected_finalizer_source_lines': [block.finalbody[0].lineno, block.finalbody[-1].end_lineno], 'checks': results, 'status': 'pass'}
Path('/tmp/gufo-loom-comparison-evidence/lifecycle-cpu-regression.json').write_text(json.dumps(record, indent=2) + '\n')
print('PASS: nine lifecycle cases; exactly one native stop call per case; no server/process launched')
