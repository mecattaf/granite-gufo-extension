"""Small reviewed excerpts only; full private captures stay outside source history."""
import hashlib
import json
from pathlib import Path
import score

ROOT = Path('/tmp/gufo-ibm-cell-quality')
MATCHED = ROOT / 'matched-loom-0.3'
HIST = ROOT / 'historical-five/strix/runs/granitevision'
CASES = json.loads(Path('/tmp/gufo-ibm-benchmark-corpus-vision/manifest-matched-eight.json').read_text())[:5]
RUN = json.loads((MATCHED / 'report.json').read_text())
assert RUN['status'] == 'pass'
assert all(r['capture_matches_native_harness'] and r['capture_finish_reason'] == 'stop' for r in RUN['observations'])

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def teacher(page):
    case = CASES[page - 1]
    path = Path(case['reference_json'])
    data = json.loads(path.read_text())
    assert data['model_revision'] == RUN['base_revision'] and data['finish'] == 'eos'
    return score.table_rows(data['decoded_with_special_tokens']), {'path': str(path), 'sha256': sha(path), 'image_sha256': case['image_sha256'], 'serving_output_sha256': case['expected_output_sha256']}

q3 = score.table_rows((MATCHED / 'p3-full-output.txt').read_text())
b3, b3proof = teacher(3)
assert q3[1][6] == '1' and b3[1][6] == ''
assert q3[3][5] == '−0.29' and b3[3][5] == '0.29'
assert q3[12][16] == '0' and b3[12][16] == ''
matched_scope = 'Same current table crop and official tables_html user task. Full Q4 capture hash-matches the canonical serving harness. Q4/F16 versus BF16 also differs in runtime, image kernels and one prompt token, so this is not isolated quantization causality.'
article3 = 'Visually reviewed original published Table 1, G. Soda and A. Zaheer (2012), A network perspective on organizational architecture: performance effects of the interplay of formal and informal organization, Strategic Management Journal 33(6):751–771, printed p764; DOI 10.1002/smj.1966; primary publisher page https://sms.onlinelibrary.wiley.com/doi/abs/10.1002/smj.1966. Image p3-triangular.png SHA256875ad37098135c39e264db7518ee6aedcdf3cb9f7f62059c4feab597d190dd5c.'
examples = []
for location, expected, before, after, assessment in [
    ('p3, variable1 Number of direct reports, correlation column2', '', q3[1][6], b3[1][6], 'Q4 invents a value in the blank upper triangle; BF16 preserves this blank.'),
    ('p3, variable3 Structural holes in informal network, correlation column1', '0.29', q3[3][5], b3[3][5], 'Q4 adds a minus sign absent from the source; BF16 preserves the printed positive value.'),
    ('p3, variable12, diagonal correlation column12', '1', q3[12][16], b3[12][16], 'Both pipelines remain wrong on this cell: Q4 emits0 and BF16 leaves it blank. This is retained as a limitation, not an improvement.'),
]:
    examples.append({'reviewed': True, 'case_id': 'p3-triangular-table', 'location': location, 'expected': expected, 'source_of_expected': article3, 'scope': matched_scope, 'assessment': assessment, 'before': {'label': 'Matched standalone Loom0.3', 'precision': 'Q4_K_M language + F16 projector', 'text': before}, 'after': {'label': 'Pinned HF teacher, matched exactly by native Gufo', 'precision': 'BF16', 'text': after}, 'evidence': {'q4_capture': str(MATCHED / 'p3-full-output.txt'), 'q4_capture_sha256': sha(MATCHED / 'p3-full-output.txt'), 'bf16': b3proof}})

old1 = score.table_rows((HIST / 'p1-1.md').read_text())
new1 = score.table_rows((MATCHED / 'p1-full-output.txt').read_text())
oldcell = next(r for r in old1 if r and r[0] == 'Marketing intensity')[4]
newcell = next(r for r in new1 if r and r[0] == 'Marketing intensity')[4]
assert oldcell == '0.00445**' and newcell == '0.0045** (0.004)'
examples.append({'reviewed': True, 'case_id': 'p1-regression-table', 'location': 'p1, Marketing intensity, ModelIV coefficient', 'expected': '0.0045**', 'source_of_expected': 'Visually reviewed published Table3 Exponential hazard model results for product termination, Walking a Slippery Line, printedp1757. Original p1-regression.png; unchanged keyed gold agrees.', 'scope': 'Historical full-page/generic-system-task versus current crop/official-task, both using the same Loom0.3 Q4 package. This demonstrates a workflow improvement, not a precision improvement.', 'assessment': 'The historical doubled digit is absent after switching to the proper crop/task. Current matched Q4 and BF16 both preserve this coefficient.', 'before': {'label': 'Historical full-page Loom0.3', 'precision': 'Q4_K_M language + F16 projector', 'text': oldcell}, 'after': {'label': 'Current crop/task Loom0.3', 'precision': 'Q4_K_M language + F16 projector', 'text': newcell.split(' (')[0]}, 'evidence': {'historical_output': str(HIST / 'p1-1.md'), 'historical_sha256': sha(HIST / 'p1-1.md'), 'current_output': str(MATCHED / 'p1-full-output.txt'), 'current_sha256': sha(MATCHED / 'p1-full-output.txt')}})

old4 = score.table_rows((HIST / 'p4-1.md').read_text())
new4 = score.table_rows((MATCHED / 'p4-full-output.txt').read_text())
old_ecis = [r for r in old4 if 'ECI' in r[:2]]
new_ecis = [r for r in new4 if r and r[0] == 'ECI']
assert len(old_ecis) == 1 and len(new_ecis) == 2
assert new_ecis[1][1] == '-0.462'
examples.append({'reviewed': True, 'case_id': 'p4-ranking-table', 'location': 'p4, lower2018 panel, Kuwait ECI', 'expected': '-0.462', 'source_of_expected': 'Visually reviewed original p4-ranking.png, Table5 SDV of High ECI Countries2013(up),2018(down): the lower Kuwait ECI is−0.462. Each panel has18 ranking rows.', 'scope': 'Historical whole-page/generic-system-task versus current crop/official-task, same Loom0.3 Q4 package; not a controlled quantization test.', 'assessment': 'Historical output contains only the upper2013 table. Current Q4 preserves both panels, including this lower-panel cell; current BF16 does too.', 'before': {'label': 'Historical Loom0.3: lower2018 panel absent', 'precision': 'Q4_K_M language + F16 projector', 'text': ''}, 'after': {'label': 'Current crop/task Loom0.3', 'precision': 'Q4_K_M language + F16 projector', 'text': new_ecis[1][1]}, 'evidence': {'historical_output': str(HIST / 'p4-1.md'), 'historical_sha256': sha(HIST / 'p4-1.md'), 'current_output': str(MATCHED / 'p4-full-output.txt'), 'current_sha256': sha(MATCHED / 'p4-full-output.txt')}})

output = {'schema': 'granite.reviewed-cell-examples.v1', 'scope': 'Three deliberately selected historical problem pages, not an unbiased model-quality benchmark. Full outputs remain private outside source history. The unchanged partial scorer ignores captions, labels and much structure.', 'examples': examples, 'matched_quality_report': {'path': str(MATCHED / 'report.json'), 'sha256': sha(MATCHED / 'report.json')}, 'teacher_quality_report': {'path': str(ROOT / 'teacher-quality.json'), 'sha256': sha(ROOT / 'teacher-quality.json')}}
controls_path = ROOT / 'p3-prefix-control-results.json'
controls = json.loads(controls_path.read_text())
assert controls['status'] == 'pass'
assert controls['bf16_insert_space_token']['generated_ids_equal_original']
assert controls['q4_remove_space_token']['identical_to_official_q4_output']
output['framing_controls'] = {'path': str(controls_path), 'sha256': sha(controls_path), 'assessment': 'BF16 with the eight-space token retains all original generated IDs/EOS. Q4 without that token retains byte-identical complete output. This exact prefix difference explains none of the observed p3 gap; vision/projector/runtime differences still prevent isolated precision causality.'}
for example in examples[:3]:
    example['scope'] += ' Both isolated framing controls retain their original complete outputs; the exact extra space token does not explain this difference.'
(ROOT / 'quality-examples.json').write_text(json.dumps(output, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({'examples': len(examples), 'artifact': str(ROOT / 'quality-examples.json'), 'sha256': sha(ROOT / 'quality-examples.json')}, indent=2))
