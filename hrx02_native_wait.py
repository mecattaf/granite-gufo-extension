# Copyright 2026 The IREE Authors
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

# Exact inspected native functions from ROCm/hrx-system@0cd370f2baaa0cfef47cc23007f1a109906f8a52.
import http.client
import json

def control(address, method, path, expected, *, session=None, body=None, headers=None):
    connection = http.client.HTTPConnection(address.hostname, address.port)
    fields = dict(headers or {})
    if session is not None:
        fields["X-Loom-Session"] = session
    try:
        connection.request(method, path, body=body, headers=fields)
        response = connection.getresponse()
        payload = response.read()
        if response.status != expected:
            raise RuntimeError(f"{method} {path}: {response.status}, {payload!r}")
        return json.loads(payload)
    finally:
        connection.close()

def wait_status(address, *, model=None, **fields):
    """Wait for current owner state, independently of lossy retained events."""
    while True:
        models = control(address, "GET", "/v1/status", 200)["data"]
        if model is None:
            if len(models) != 1:
                raise ValueError("status wait requires a model in a routed server")
            selected = models[0]
        else:
            selected = next(item for item in models if item["id"] == model)
        details = selected["loom"]
        if "error" in details:
            raise RuntimeError(f"model {selected['id']!r} failed: {details}")
        state = details["status"]
        if all(state[key] == value for key, value in fields.items()):
            return state
