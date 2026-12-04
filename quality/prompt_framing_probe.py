"""CPU replay of the exact published package's image-message prefix decision."""
import hashlib
import json
from pathlib import Path
from tokenizers import Tokenizer

ROOT = Path('/tmp/gufo-ibm-cell-quality')
CORPUS = Path('/tmp/gufo-ibm-benchmark-corpus-vision')
PKG = Path('/var/tmp/granite-docling/bench/models/granite-vision-5.0-4b-loom')
tok = Tokenizer.from_file(str(PKG / 'tokenizer.json'))
config = json.loads((PKG / 'llm_config.json').read_text())
assert config['chat']['bos'] == '' and config['bos_id'] is None
assert config['chat']['user_prefix'].endswith(' ' * 8)
assert config['chat']['user_prefix_parts'] + ' ' * 8 == config['chat']['user_prefix']
assert tok.encode(' ' * 8, add_special_tokens=False).ids == [260]
cases = json.loads((CORPUS / 'manifest-matched-eight.json').read_text())[:5]
run = json.loads((ROOT / 'matched-loom-0.3/report.json').read_text())
proof = {'schema': 'granite.loom-framing-probe.v1', 'scope': 'CPU source and tokenizer replay, no inference; exact input token counts checked against observed native serving counts', 'package_revision': run['package_revision'], 'tokenizer_sha256': hashlib.sha256((PKG / 'tokenizer.json').read_bytes()).hexdigest(), 'bos': None, 'extra_token': {'id': 260, 'text': '        ', 'location': 'after user role delimiter and before image embeddings'}, 'source': 'program/control.loom:chat_message selects full user_prefix when an image is present (short_prefix=has_parts AND vision_absent); vision_prepare_input tokenizes the preceding segment separately; no BOS is added', 'cases': []}
for observation in run['observations']:
    case = next(c for c in cases if c['source_case_id'] == observation['case_id'])
    ref = json.loads(Path(case['reference_json']).read_text())
    ids = ref['input_ids']
    if len(ids) == 1 and isinstance(ids[0], list):
        ids = ids[0]
    rendered = ref['rendered_chat']
    prefix, suffix = rendered.split('<image>')
    pre = tok.encode(prefix, add_special_tokens=False).ids
    post = tok.encode(suffix, add_special_tokens=False).ids
    image_rows = len(ids) - len(pre) - len(post)
    assert image_rows > 0
    expected = pre + [100266] * image_rows + post
    assert expected == ids, 'HF tokenization replay mismatch'
    loom_pre = tok.encode(prefix + ' ' * 8, add_special_tokens=False).ids
    assert loom_pre == pre + [260]
    assert post == tok.encode('\n' + case['prompt'] + '<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>', add_special_tokens=False).ids
    loom_count = len(loom_pre) + image_rows + len(post)
    assert loom_count == observation['capture_usage']['prompt_tokens']
    proof['cases'].append({'case_id': case['source_case_id'], 'image_rows': image_rows, 'hf_input_tokens': len(ids), 'replayed_loom_input_tokens': loom_count, 'observed_loom_input_tokens': observation['capture_usage']['prompt_tokens'], 'difference': 1, 'all_other_nonimage_token_ids_equal': True})
(ROOT / 'prompt-framing-proof.json').write_text(json.dumps(proof, indent=2) + '\n')
print(json.dumps(proof, indent=2))
