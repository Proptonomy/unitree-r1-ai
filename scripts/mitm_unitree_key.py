"""mitmproxy addon: read our robot's Wi-Fi AES key from the Unitree app's own traffic.

The Unitree app downloads every bound robot's per-device key from
`<region>-robot-api.unitree.com/device/bind/list` (field `key`, or `gcm_key`). The cloud's bot
protection blocks the command-line fetch, but the real app gets through, so we read the answer
the app receives. Run only against your own account and robot.

    mitmdump -q --allow-hosts 'unitree\\.com' -s scripts/mitm_unitree_key.py

`--allow-hosts` means only Unitree's servers are decrypted; all other phone traffic passes
through untouched. This addon prints only Unitree request paths (no bodies, no tokens) and, from
the device list, each robot's serial number and key. Nothing is written to disk.
"""

import json

from mitmproxy import http

seen_paths = set()


def request(flow: http.HTTPFlow) -> None:
    if not flow.request.pretty_host.endswith("unitree.com"):
        return
    path = flow.request.path.split("?")[0]
    if path not in seen_paths:  # shows the app's traffic is coming through, once per endpoint
        seen_paths.add(path)
        print("seen: %s%s" % (flow.request.pretty_host, path), flush=True)


def response(flow: http.HTTPFlow) -> None:
    if not flow.request.pretty_host.endswith("unitree.com"):
        return
    if not flow.request.path.split("?")[0].endswith("device/bind/list") or flow.response is None:
        return
    try:
        result = json.loads(flow.response.get_text() or "")
    except ValueError:
        print("device/bind/list answered, but not with JSON (status %s)" % flow.response.status_code, flush=True)
        return
    devices = result.get("data") or []
    if not devices:
        print("device/bind/list: no robots in the answer (code %s)" % result.get("code"), flush=True)
    for d in devices:
        key = d.get("key") or d.get("gcm_key") or ""
        print("\n=== robot %s (%s, %s)" % (d.get("sn", "?"), d.get("series", "?"), d.get("alias") or d.get("name") or ""), flush=True)
        print("    AES key: %s" % (key or "(empty: the cloud returned no key for this robot)"), flush=True)
