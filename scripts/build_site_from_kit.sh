#!/usr/bin/env bash
# Builds the course website (site/index.html and its unit pages, sources page and assets) from the signal-desk-ui kit.
# Usage: scripts/build_site_from_kit.sh /path/to/signal-desk-ui
# The kit checkout needs its packages installed (npm ci). The older pages (earlier-index.html, learn.html, experiments.html,
# the packet pages, earlier-sources.html) stay in site/ and are listed on the start page under "Earlier notes".
set -euo pipefail

KIT="${1:?Usage: scripts/build_site_from_kit.sh /path/to/signal-desk-ui}"
KIT="$(cd "$KIT" && pwd)"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SET="courses/stanford-cs336"

[ -f "$KIT/scripts/site-export-cli.tsx" ] || { echo "$KIT is not a signal-desk-ui checkout with the site exporter." >&2; exit 1; }
[ -d "$KIT/node_modules" ] || { echo "Run npm ci in $KIT first." >&2; exit 1; }

# The older pages and their titles, in the order the start page lists them.
LIST="$(mktemp)"
trap 'rm -f "$LIST"' EXIT
python3 - "$HERE/site" > "$LIST" <<'PY'
import json, re, sys
from pathlib import Path
site = Path(sys.argv[1])
order = ["earlier-index.html", "experiments.html", "earlier-sources.html", "learn.html"] + sorted(p.name for p in site.glob("packet-*.html"))
out = []
for name in order:
    f = site / name
    if f.exists():
        m = re.search(r"<title>([^<]*)</title>", f.read_text(encoding="utf-8"))
        out.append({"href": name, "title": (m.group(1) if m else name).strip()})
print(json.dumps(out, indent=2))
PY

COMMIT="$(git -C "$KIT" rev-parse HEAD)"
( cd "$KIT" && npm run --silent site:export -- "$SET" --out "$HERE/site" --earlier "$LIST" --commit "$COMMIT" )
echo "Built $HERE/site from signal-desk-ui $COMMIT. Open site/index.html."
