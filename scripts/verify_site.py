#!/usr/bin/env python3
"""Verify Signal Desk site manifest hashes, local links, zero external CDN dependencies, and zero cliches."""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
CLICHES = ["revolutionary", "paradigm shift", "state-of-the-art", "holistic", "unlocks", "seamless", "game-changer", "synergy"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    errors: list[str] = []
    manifest_path = SITE / "manifest.json"
    if not manifest_path.exists():
        print("FAIL: site/manifest.json missing", file=sys.stderr)
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for fname, expected in manifest.get("files", {}).items():
        fp = SITE / fname
        if not fp.exists():
            errors.append(f"missing file in manifest: {fname}")
            continue
        actual = sha256_file(fp)
        if actual != expected:
            errors.append(f"sha256 mismatch for {fname}")

    for html_file in sorted(SITE.glob("*.html")):
        txt = html_file.read_text(encoding="utf-8")
        for m in re.finditer(r'<(?:script|link|img)[^>]+(?:src|href)=["\'](https?://[^"\']+)["\']', txt, re.I):
            errors.append(f"{html_file.name}: forbidden external asset {m.group(1)}")
        for m in re.finditer(r'href=["\']([^"\'#]+)["\']', txt):
            href = m.group(1)
            if href.startswith(("http://", "https://", "mailto:")):
                continue
            if not (SITE / href).exists():
                errors.append(f"{html_file.name}: broken local link {href}")
        low = txt.lower()
        for c in CLICHES:
            if re.search(r"\b" + re.escape(c) + r"\b", low):
                errors.append(f"{html_file.name}: marketing cliche {c!r}")

    if errors:
        for e in errors:
            print(f"FAIL: {e}", file=sys.stderr)
        return 1
    print(f"PASS: verified {len(manifest.get('files', {}))} site files, 0 broken links, 0 external assets, 0 cliches")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
