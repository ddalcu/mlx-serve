#!/usr/bin/env python3
"""Return 0 iff every pin in Package.resolved matches .build/workspace-state.json and checkouts/."""

import json
import os
import sys


def checkouts_match(resolved_path: str = "Package.resolved", build_dir: str = ".build") -> bool:
    """True when every Package.resolved pin matches workspace-state.json and exists under checkouts/."""
    try:
        with open(resolved_path, encoding="utf-8") as fh:
            pr = json.load(fh)
        with open(os.path.join(build_dir, "workspace-state.json"), encoding="utf-8") as fh:
            ws = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return False

    if not isinstance(pr, dict) or not isinstance(ws, dict):
        return False
    pins = pr.get("pins")
    deps = ws.get("object", {}).get("dependencies")
    if not isinstance(pins, list) or not pins or not isinstance(deps, list):
        return False

    ws_map = {}
    for dep in deps:
        if not isinstance(dep, dict):
            return False
        ident = dep.get("packageRef", {}).get("identity")
        subpath = dep.get("subpath")
        checkout = dep.get("state", {}).get("checkoutState")
        if ident and isinstance(subpath, str) and isinstance(checkout, dict):
            ws_map[ident] = (subpath, checkout)

    for pin in pins:
        if not isinstance(pin, dict):
            return False
        ident = pin.get("identity")
        state = pin.get("state")
        if not ident or not isinstance(state, dict) or ident not in ws_map:
            return False
        subpath, checkout = ws_map[ident]
        if not subpath or not os.path.isdir(os.path.join(build_dir, "checkouts", subpath)):
            return False
        if checkout.get("revision") != state.get("revision"):
            return False
        if checkout.get("version") != state.get("version"):
            return False
        if checkout.get("branch") != state.get("branch"):
            return False

    return True


def main(argv: list[str]) -> int:
    resolved_path = argv[1] if len(argv) > 1 else "Package.resolved"
    build_dir = argv[2] if len(argv) > 2 else ".build"
    return 0 if checkouts_match(resolved_path, build_dir) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
