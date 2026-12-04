#!/usr/bin/env python3
"""Independent CPU oracle: official tokenizers 0.23.1 + Python Jinja 3.1.6.

No extension code is imported. Input model files must already be local.
Run once per pinned model directory; fixtures record hashes of every input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cases() -> dict:
    text = ["", "hello", " hello  world\n\t", "don't WE'RE I've", "café naïve Ελληνικά 中文 العربية 😀",
            "e\u0301 é\r\n\u00a0", "1234567890 -0.003 1.25e-4", "<|start_of_role|>user<|end_of_role|>Hi<|end_of_text|>\n",
            '<doclang><table><ched/>A<fcel/>0.42<nl/></table></doclang>', "<image><fake_token_around_image><row_1_col_1><global-img>"]
    chat = [
        {"name": "text", "messages": [{"role": "user", "content": "Hello"}]},
        {"name": "system", "messages": [{"role": "system", "content": "Exact system\nmessage."}, {"role": "user", "content": "Question"}]},
        {"name": "blocks", "messages": [{"role": "user", "content": [{"type": "text", "text": "before"}, {"type": "image"}, {"type": "text", "text": "after"}]}]},
        {"name": "history", "messages": [{"role": "user", "content": "A"}, {"role": "assistant", "content": "B"}, {"role": "user", "content": "C"}]},
        {"name": "no_generation", "messages": [{"role": "user", "content": "A"}], "add_generation_prompt": False},
        {"name": "controls", "messages": [{"role": "user", "content": "A"}], "controls": {"format": "é", "count": 2, "numbers": [1.0, 0.000001, 1e16, -0.0, 1e-4]}},
        {"name": "tool", "tools": [{"type": "function", "function": {"name": "look", "description": "a < b & é", "parameters": {"type": "object", "properties": {"x": {"type": "string"}}}}}],
         "messages": [{"role": "user", "content": "Find"}, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "look", "arguments": {"x": "é"}}}]}, {"role": "tool", "content": "one"}, {"role": "tool", "content": "two"}]},
    ]
    for tag in ("chart2code", "chart2csv", "chart2summary", "tables_html", "tables_otsl"):
        for content in (f"discard <image><{tag}> ignored", f"discard <{tag}><image> ignored", f"<__media_42__><{tag}><__ollama_media_7__>", f"<{tag}> text only"):
            chat.append({"name": f"{tag}-{len(chat)}", "messages": [{"role": "user", "content": content}]})
    return {"text": text, "chat": chat}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--template", type=Path)
    parser.add_argument("--template-only", action="store_true", help="capture template strings without a model tokenizer")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.template_only and args.model_dir is None:
        parser.error("--model-dir is required unless --template-only")
    if args.template_only and args.template is None:
        parser.error("--template-only requires --template")
    import tokenizers
    import jinja2
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    if tokenizers.__version__ != "0.23.1" or jinja2.__version__ != "3.1.6":
        raise SystemExit(f"Requires tokenizers 0.23.1 + Jinja2 3.1.6, got {tokenizers.__version__}, {jinja2.__version__}")
    root = args.model_dir
    tokenizer_file = root / "tokenizer.json" if root else None
    template_file = args.template or root / "chat_template.jinja"
    tokenizer = None
    if not args.template_only:
        tokenizer = tokenizers.Tokenizer.from_file(str(tokenizer_file))
        tokenizer.no_padding()
        tokenizer.no_truncation()
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda value, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
        value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
    template = env.from_string(template_file.read_text())
    result = {"schema": 1, "versions": {"tokenizers": tokenizers.__version__, "jinja2": jinja2.__version__},
              "inputs": {"chat_template.jinja": sha(template_file)}, "encode": [], "chat": []}
    if tokenizer:
        result["inputs"]["tokenizer.json"] = sha(tokenizer_file)
    for text in cases()["text"] if tokenizer else []:
        for special in (False, True):
            ids = tokenizer.encode(text, add_special_tokens=special).ids
            result["encode"].append({"text": text, "special": special, "ids": ids,
                                     "decoded": tokenizer.decode(ids, skip_special_tokens=False),
                                     "decoded_skip_special": tokenizer.decode(ids, skip_special_tokens=True)})
    for source in cases()["chat"]:
        context = {"add_generation_prompt": True, "bos_token": "<|end_of_text|>", "eos_token": "<|end_of_text|>", "pad_token": "<|pad|>", **source}
        name = context.pop("name")
        rendered = template.render(**context)
        case = {"name": name, "context": context, "rendered": rendered}
        if tokenizer:
            case["ids"] = tokenizer.encode(rendered, add_special_tokens=False).ids
        result["chat"].append(case)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(f"Wrote {len(result['encode'])} encoding and {len(result['chat'])} chat cases to {args.out}")


if __name__ == "__main__":
    main()
