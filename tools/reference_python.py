#!/usr/bin/env python3
"""Run a script in the installed reference's exact Python closure.

Read only literal environment assignments from the executable wrapper as data;
never source it or evaluate its shell fragments.
"""
import os
from pathlib import Path
import re
import shlex
import sys

wrapper = Path.home() / ".local/state/nix/profiles/granite-docling/bin/granite-docling"
lines = wrapper.read_text().splitlines()
python_paths = [shlex.split(line.removeprefix("export "))[0].partition("=")[2]
                for line in lines if line.startswith("export PYTHONPATH=")]
executions = [shlex.split(line)[1] for line in lines if line.startswith("exec ")]
library_paths = [match.group(1) for line in lines
                 if (match := re.fullmatch(r"LD_LIBRARY_PATH='([^']+)'\$LD_LIBRARY_PATH", line))]
if len(python_paths) != 1 or len(executions) != 1:
    raise SystemExit("reference wrapper has an unfamiliar structure")
environment = os.environ.copy()
environment["PYTHONPATH"] = python_paths[0]
environment["LD_LIBRARY_PATH"] = ":".join(library_paths)
environment["HF_HUB_OFFLINE"] = "1"
environment["TRANSFORMERS_OFFLINE"] = "1"
os.execve(executions[0], [executions[0], *sys.argv[1:]], environment)
