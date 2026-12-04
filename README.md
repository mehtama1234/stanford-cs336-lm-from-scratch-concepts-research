# Stanford CS336: Language Modeling from Scratch (Spring 2026)

Source-pinned first-principles research lab for **Stanford CS336: Language Modeling from Scratch (Spring 2026)** (Tatsunori Hashimoto & Percy Liang).

- Official course site: https://cs336.stanford.edu/
- Upstream executable lectures: https://github.com/stanford-cs336/lectures
- Working standard: [`AGENTS.md`](AGENTS.md) (Research-Signals provenance + 5-Rung Why-Ladder + MML 3-Layer contract).

## Quick Verification

```bash
python3 scripts/why_ladder.py validate-all analysis/why-ladder
python3 experiments/run_all.py
python3 scripts/build_site.py
python3 scripts/verify_site.py
```

## Website

`site/index.html` is the course's start page, built from the signal-desk-ui kit: one page for each of the six units, a sources page with every number of the course packet, its source and where in it, and the kit's own CSS, one script and fonts in `site/sd-kit/`. It makes no network request. The older notes (the packet pages, the lab, the evidence ledger, `learn.html`) stay in `site/` and are listed on the start page under "Earlier notes".

To rebuild it, with a signal-desk-ui checkout beside this one (run `npm ci` there once):

```bash
scripts/build_site_from_kit.sh ../signal-desk-ui
```

Open `site/index.html` in a browser; the folder also works from any static host. `site/site.json` records the kit commit and the export date. `python3 scripts/build_site.py` rebuilds only the earlier pages.
