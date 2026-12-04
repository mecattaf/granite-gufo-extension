"""Representation diagnostic; retain every cell and use the unchanged scorer."""
import hashlib
import json
from pathlib import Path
import score

ROOT = Path('/tmp/gufo-ibm-cell-quality')
report = json.loads((ROOT / 'teacher-quality.json').read_text())
for page in report['systems']['vision']['pages']:
    text = json.loads(Path(page['reference_json']).read_text())['decoded_with_special_tokens']
    rows = score.table_rows(text)
    # This projection changes only the container syntax. The original scorer's
    # Markdown branch then handles its existing coefficient/SE convention.
    assert all(not any(ch in cell for ch in '|\r\n') for row in rows for cell in row)
    rendered = '\n'.join('| ' + ' | '.join(row) + ' |' for row in rows)
    assert len(rendered.splitlines()) == len(rows)
    total, errors = score.score(page['page'], rendered)
    page['variants']['all_cells_gfm_projection'] = {
        'description': 'Every cell from unchanged score.table_rows, in original row/column order, serialized as GFM; no columns or values removed. Existing Markdown coefficient/SE split applies.',
        'nonempty_gold_cells': total,
        'error_count': len(errors),
        'errors_on_nonempty_gold': sum(bool(x[2]) for x in errors),
        'errors_on_gold_blanks': sum(not x[2] for x in errors),
        'errors': [{'gold_row': r, 'gold_column': c, 'expected_normalized': a, 'observed_normalized': b} for r, c, a, b in errors],
        'rendered_for_scorer_sha256': hashlib.sha256(rendered.encode()).hexdigest(),
    }
    (ROOT / (page['page'] + '-bf16-all-cells.gfm')).write_text(rendered + '\n')
name = 'all_cells_gfm_projection'
fields = ['nonempty_gold_cells', 'error_count', 'errors_on_nonempty_gold', 'errors_on_gold_blanks']
report['systems']['vision']['totals'][name] = {key: sum(p['variants'][name][key] for p in report['systems']['vision']['pages']) for key in fields}
report['systems']['vision']['totals'][name]['gold_positions_including_blanks'] = sum(p['gold_positions_including_blanks'] for p in report['systems']['vision']['pages'])
(ROOT / 'teacher-quality.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps({'totals': report['systems']['vision']['totals'], 'per_page': {p['page']: {k: v['error_count'] for k, v in p['variants'].items()} for p in report['systems']['vision']['pages']}}, indent=2))
