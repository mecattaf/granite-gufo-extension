"""CPU-only content token count; no model, Torch, or device import."""
import hashlib
import json
from pathlib import Path
from tokenizers import Tokenizer
root = Path('/tmp/gufo-ibm-cell-quality')
tokenizer_path = Path('/var/tmp/granite-docling/bench/models/granite-vision-5.0-4b-loom/tokenizer.json')
tokenizer = Tokenizer.from_file(str(tokenizer_path))
result = {'schema': 'granite.loom-content-token-accounting.v1', 'scope': 'C1 p3 complete captures; actual API counters preserved; retokenization is diagnostic only', 'tokenizer_sha256': hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(), 'eos_id': 100257, 'captures': []}
for runtime, directory in [('standalone-loom-0.3', 'matched-loom-0.3'), ('standalone-loom-0.2', 'matched-standalone02'), ('gufo-loom-0.2', 'matched-gufo02')]:
    report_path = root / directory / 'report.json'
    report = json.loads(report_path.read_text())
    row = next(r for r in report['observations'] if r['case_id'] == 'p3-triangular-table')
    content = (root / directory / 'p3-full-output.txt').read_text()
    ids = tokenizer.encode(content, add_special_tokens=False).ids
    digest = hashlib.sha256(content.encode()).hexdigest()
    assert row['capture_finish_reason'] == 'stop' and row['capture_sha256'] == digest
    result['captures'].append({'runtime': runtime, 'report_sha256': hashlib.sha256(report_path.read_bytes()).hexdigest(), 'output_sha256': digest, 'actual_finish_reason': row['capture_finish_reason'], 'api_completion_tokens': row['capture_usage']['completion_tokens'], 'retokenized_content_tokens': len(ids), 'eos_ids_in_content': ids.count(result['eos_id'])})
Path('/tmp/gufo-loom-comparison-evidence/content-token-accounting.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
