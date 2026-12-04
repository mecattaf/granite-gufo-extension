"""Reuse the unchanged keyed-cell scorer on only the five approved references."""
import collections
import hashlib
import json
from pathlib import Path
import dclg
import gold
import score

ROOT=Path('/tmp/gufo-ibm-cell-quality')
PIN={'docling':'1a542535d21bf6cc423f9b0fa96e94641b65217a','vision':'3f336654d2c97e104c69039dbaa86aad50754069'}
report={'schema':'granite.partial-keyed-cell-quality.v1','scope':'five approved keyed pages only; independent pinned BF16 teacher text; no GPU or inference','helpers':json.loads((ROOT/'helpers.json').read_text()),'limitations':['This is the unchanged old partial keyed-cell metric, not full-page accuracy. Gold includes numeric values, significance marks, Yes entries and ranked industry names.','Leftmost row labels are discarded; headers, captions, prose, reading order, formulas and general structure are not graded. Ordered dynamic row alignment can conceal row attribution errors and extra rows.','Normalization intentionally equates minus/dash glyphs and leading-zero variants and strips some markup. HTML rowspan/colspan are not expanded by this scorer.','The denominator counts nonempty gold cells, while errors also include nonempty predictions in gold blanks. Do not interpret one-minus-errors/786 as a conventional accuracy without this qualification.','Vision uses five table crops and the official tables_html task; prior whole-page generic Loom prompts differed. No difference can be attributed solely to quantization.','Future Loom quality capture must be untimed, private, use identical request/image/precision controls, and hash-match the timed complete response before linking quality to speed.'],'systems':{}}
for family in ['docling','vision']:
 manifest=Path('/tmp/gufo-ibm-benchmark-corpus-'+family+'/manifest-matched-eight.json')
 cases=json.loads(manifest.read_text())[:5]
 assert len(cases)==5
 rows=[]
 for index,case in enumerate(cases,1):
  key='p'+str(index)
  assert case['source_case_id'].startswith(key+'-')
  refpath=Path(case['reference_json'])
  assert str(refpath).startswith('/tmp/gufo-ibm-evidence/')
  raw=refpath.read_bytes();ref=json.loads(raw)
  assert ref['model_revision']==PIN[family]
  assert ref['finish']=='eos' and ref['generated_ids'][-1]==ref['eos_token_id']
  if 'serving_output_sha256' in ref:assert ref['serving_output_sha256']==case['expected_output_sha256']
  text=ref['decoded_with_special_tokens']
  record={'page':key,'source_case_id':case['source_case_id'],'reference_json':str(refpath),'reference_json_sha256':hashlib.sha256(raw).hexdigest(),'decoded_text_sha256':hashlib.sha256(text.encode()).hexdigest(),'bench_expected_serving_output_sha256':case['expected_output_sha256'],'finish':ref['finish'],'generated_ids_including_eos':len(ref['generated_ids']),'model_revision':ref['model_revision'],'versions':ref['versions'],'nonempty_gold_cells':sum(bool(score.norm(c)) for r in gold.GOLD[key] for c in r),'gold_positions_including_blanks':sum(len(r) for r in gold.GOLD[key]),'variants':{}}
  variants={'repeat':dclg.to_gfm(text,'repeat'),'empty':dclg.to_gfm(text,'empty')} if family=='docling' else {'raw_html':text}
  if family=='docling':record['doclang_inventory']=dclg.inventory(text)
  for name,rendered in variants.items():
   total,errors=score.score(key,rendered)
   parsed=score.table_rows(rendered)
   assert total==record['nonempty_gold_cells']
   record['variants'][name]={'nonempty_gold_cells':total,'error_count':len(errors),'errors_on_nonempty_gold':sum(bool(x[2]) for x in errors),'errors_on_gold_blanks':sum(not x[2] for x in errors),'errors':[{'gold_row':r,'gold_column':c,'expected_normalized':a,'observed_normalized':b} for r,c,a,b in errors],'parsed_table_rows':len(parsed),'parsed_row_width_counts':dict(collections.Counter(map(len,parsed))),'rendered_for_scorer_sha256':hashlib.sha256(rendered.encode()).hexdigest()}
  rows.append(record)
 variants=rows[0]['variants'].keys()
 report['systems'][family]={'precision':'original BF16 weights','input_scope':'complete page' if family=='docling' else 'table crop; official tables_html task','pages':rows,'totals':{name:{'nonempty_gold_cells':sum(x['variants'][name]['nonempty_gold_cells'] for x in rows),'gold_positions_including_blanks':sum(x['gold_positions_including_blanks'] for x in rows),'error_count':sum(x['variants'][name]['error_count'] for x in rows),'errors_on_nonempty_gold':sum(x['variants'][name]['errors_on_nonempty_gold'] for x in rows),'errors_on_gold_blanks':sum(x['variants'][name]['errors_on_gold_blanks'] for x in rows)} for name in variants}}
(ROOT/'teacher-quality.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({family:{'totals':data['totals'],'per_page':{r['page']:{v:s['error_count'] for v,s in r['variants'].items()} for r in data['pages']}} for family,data in report['systems'].items()},indent=2))
