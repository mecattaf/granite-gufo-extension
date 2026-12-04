"""Prepare a native HF message control matching Loom's extra space token."""
import json
from pathlib import Path
from transformers import AutoProcessor

ROOT = Path('/tmp/gufo-ibm-cell-quality')
case = json.loads(Path('/tmp/gufo-ibm-benchmark-corpus-vision/manifest-matched-eight.json').read_text())[2]
ref = json.loads(Path(case['reference_json']).read_text())
processor = AutoProcessor.from_pretrained('/var/lib/local-models/granite-vision-5.0-4b-bf16', local_files_only=True)
messages = [{'role': 'user', 'content': [{'type': 'text', 'text': '        '}, {'type': 'image'}, {'type': 'text', 'text': case['prompt']}]}]
rendered = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
expected = ref['rendered_chat'].replace('<image>', '        <image>', 1)
report = {'scope': 'CPU template-only probe; native HF message content, no harness modifications or inference', 'matches_loom_space_prefix': rendered == expected, 'rendered': rendered, 'expected': expected}
(ROOT / 'hf-space-prefix-template-proof.json').write_text(json.dumps(report, indent=2) + '\n')
assert rendered == expected, 'native message composition did not match; do not run this control'
(ROOT / 'p3-space-prefix-messages.json').write_text(json.dumps(messages, indent=2) + '\n')
print('Native HF messages reproduce exactly eight spaces before image; all other rendered bytes equal. Prepared p3-space-prefix-messages.json')
