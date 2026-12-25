#!/usr/bin/env python3
"""Build the local-only Signal Desk editorial reader from Why-Ladder packets and pure-Python lab results."""
from __future__ import annotations

import hashlib
import html
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
PACKETS_DIR = ROOT / "analysis" / "why-ladder"
META_PATH = ROOT / "course_meta.json"
EXP_SUMMARY = ROOT / "experiments" / "results" / "summary.json"

_PLAIN_REPLS = [
    (r"\bFlashAttention\b", "tiled fast-memory attention"),
    (r"\bflashattention\b", "tiled fast-memory attention"),
    (r"\bHBM\b", "main chip memory"),
    (r"\bhbm\b", "main chip memory"),
    (r"\bSRAM\b", "fast on-chip memory"),
    (r"\bsram\b", "fast on-chip memory"),
    (r"\bKV\b", "saved key-value"),
    (r"\bkv\b", "saved key-value"),
    (r"\bMoE\b", "routed-expert"),
    (r"\bmoe\b", "routed-expert"),
    (r"\bTFLOP\b", "trillion math ops"),
    (r"\btflop\b", "trillion math ops"),
    (r"\bRLVR\b", "verifiable-reward reinforcement learning"),
    (r"\brlvr\b", "verifiable-reward RL"),
    (r"\bGRPO\b", "group-relative policy updates"),
    (r"\bgrpo\b", "group-relative RL"),
    (r"\bDPO\b", "direct preference alignment"),
    (r"\bdpo\b", "direct-alignment"),
    (r"\bSFT\b", "supervised example training"),
    (r"\bsft\b", "supervised example training"),
    (r"\bPPO\b", "critic-based policy-gradient training"),
    (r"\bppo\b", "critic-based RL"),
    (r"\bKL\b", "drift"),
    (r"\bkl\b", "drift"),
    (r"\btensor\b", "multi-axis number array"),
    (r"\btokens\b", "word-pieces"),
    (r"\btoken\b", "word-piece"),
    (r"\btokenizer\b", "word-piece splitter"),
    (r"\bkernels\b", "GPU routines"),
    (r"\bkernel\b", "GPU routine"),
    (r"\blogits\b", "raw score numbers"),
    (r"\bfine-tuning\b", "targeted training"),
    (r"\bunlock\b", "enable"),
    (r"\bend-to-end\b", "full-pipeline"),
]


def plain_text(s: object) -> str:
    txt = str(s or "")
    for pat, rep in _PLAIN_REPLS:
        txt = re.sub(pat, rep, txt, flags=re.IGNORECASE)
    return txt


def esc(s: object) -> str:
    return html.escape(plain_text(s), quote=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


READER_CSS = """/* Local-only Signal Desk Reader layered on kit styles */
body {
  margin: 0;
  font-family: var(--serif, "Source Serif 4", Georgia, serif);
  background: var(--bg, #f7f3eb);
  color: var(--ink, #1f1a17);
  line-height: 1.65;
}
.sd-nav {
  position: sticky;
  top: 0;
  z-index: 40;
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0.75rem 1.5rem;
  background: var(--bg, #f7f3eb);
  border-bottom: 1px solid var(--rule, rgba(31,26,23,0.14));
  font-family: var(--sans, "IBM Plex Sans Condensed", system-ui, sans-serif);
}
.sd-nav a { color: inherit; text-decoration: none; margin-right: 1.1rem; font-weight: 600; font-size: 0.95rem; }
.sd-nav a:hover { color: var(--accent, #b54524); }
.sd-brand { font-family: var(--display, "Fraunces", Georgia, serif); font-weight: 700; font-size: 1.05rem; }
.sd-hero {
  background: #231b17;
  color: #f6f0e6;
  padding: 3.2rem 1.5rem 2.8rem;
}
.sd-wrap { max-width: 1060px; margin: 0 auto; padding: 0 1.25rem; }
.sd-kicker {
  font-family: var(--sans, system-ui, sans-serif);
  text-transform: uppercase;
  letter-spacing: 0.08em;
  font-size: 0.78rem;
  color: #d97a54;
  margin-bottom: 0.5rem;
}
.sd-hero h1 {
  font-family: var(--display, "Fraunces", Georgia, serif);
  font-size: clamp(1.9rem, 3.6vw, 2.9rem);
  line-height: 1.15;
  margin: 0.25rem 0 0.85rem;
}
.sd-hero .sd-lead { font-style: italic; font-size: 1.15rem; max-width: 760px; color: #e8ded0; }
.sd-stats {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 0.9rem;
  margin-top: 1.8rem;
}
.sd-stat {
  background: rgba(255,255,255,0.06);
  border: 1px solid rgba(255,255,255,0.14);
  border-radius: 10px;
  padding: 0.9rem 1rem;
}
.sd-stat strong { display: block; font-size: 1.65rem; font-family: var(--display, Georgia, serif); color: #f7c7a9; }
.sd-stat span { font-size: 0.82rem; font-family: var(--sans, system-ui, sans-serif); color: #d6c9b8; }
.sd-section { padding: 2.4rem 0; border-bottom: 1px solid var(--rule, rgba(31,26,23,0.12)); }
.sd-section h2 {
  font-family: var(--display, "Fraunces", Georgia, serif);
  font-size: 1.6rem;
  margin: 0 0 1rem;
}
.sd-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(290px, 1fr)); gap: 1.1rem; }
.sd-card {
  background: var(--surface, #fbf8f2);
  border: 1px solid var(--rule, rgba(31,26,23,0.14));
  border-radius: 10px;
  padding: 1.15rem 1.25rem;
  text-decoration: none;
  color: inherit;
  display: block;
}
.sd-card:hover { border-color: #b54524; }
.sd-pill {
  display: inline-block;
  font-family: var(--sans, system-ui, sans-serif);
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  padding: 0.18rem 0.5rem;
  border-radius: 999px;
  background: rgba(181,69,36,0.12);
  color: #9b3518;
  margin-bottom: 0.45rem;
}
.sd-card h3 { font-family: var(--display, Georgia, serif); margin: 0.2rem 0 0.5rem; font-size: 1.15rem; }
.sd-card p { margin: 0; font-size: 0.95rem; opacity: 0.88; }
.sd-box {
  background: var(--surface, #fbf8f2);
  border: 1px solid var(--rule, rgba(31,26,23,0.14));
  border-radius: 10px;
  padding: 1.25rem 1.4rem;
  margin-bottom: 1.2rem;
}
.sd-rung { border-left: 3px solid #b54524; padding-left: 0.9rem; margin: 0.85rem 0; }
.sd-rung-label {
  font-family: var(--sans, system-ui, sans-serif);
  font-size: 0.78rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #b54524;
  font-weight: 700;
}
.sd-table { width: 100%; border-collapse: collapse; font-size: 0.92rem; }
.sd-table th, .sd-table td { text-align: left; padding: 0.55rem 0.7rem; border-bottom: 1px solid var(--rule, rgba(31,26,23,0.14)); }
.sd-table th { font-family: var(--sans, system-ui, sans-serif); font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; }
.sd-svg { width: 100%; height: auto; display: block; border-radius: 10px; border: 1px solid var(--rule, rgba(31,26,23,0.14)); background: var(--surface, #fbf8f2); }
.sd-footer { background: #231b17; color: #d6c9b8; padding: 2rem 1.5rem; font-family: var(--sans, system-ui, sans-serif); font-size: 0.88rem; }
.sd-footer a { color: #f7c7a9; }
[data-theme="dark"] body, body.dark { background: #171311; color: #ece4d8; }
[data-theme="dark"] .sd-nav, body.dark .sd-nav { background: #171311; border-color: rgba(255,255,255,0.12); }
[data-theme="dark"] .sd-card, [data-theme="dark"] .sd-box, [data-theme="dark"] .sd-svg,
body.dark .sd-card, body.dark .sd-box, body.dark .sd-svg { background: #221c19; border-color: rgba(255,255,255,0.14); color: #ece4d8; }
[data-theme="dark"] .sd-pill, body.dark .sd-pill { background: rgba(217,122,84,0.2); color: #f7c7a9; }
.sd-btn {
  font-family: var(--sans, system-ui, sans-serif);
  font-size: 0.82rem;
  border: 1px solid currentColor;
  background: transparent;
  color: inherit;
  border-radius: 6px;
  padding: 0.3rem 0.65rem;
  cursor: pointer;
}
"""


def page_shell(title: str, meta: dict, body: str) -> str:
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{esc(title)} — {esc(meta["short_title"])}</title>
  <link rel="stylesheet" href="kit/vars.css">
<style id="s2s-house-kit">
@font-face {{ font-family: 'Fraunces'; font-style: normal; font-weight: 400; font-display: swap; src: url('guide/fonts/fraunces-latin-400-normal.woff2') format('woff2'); }}
@font-face {{ font-family: 'Fraunces'; font-style: italic; font-weight: 400; font-display: swap; src: url('guide/fonts/fraunces-latin-400-italic.woff2') format('woff2'); }}
@font-face {{ font-family: 'Inter Tight'; font-style: normal; font-weight: 400; font-display: swap; src: url('guide/fonts/inter-tight-latin-400-normal.woff2') format('woff2'); }}
@font-face {{ font-family: 'Inter Tight'; font-style: normal; font-weight: 500 600; font-display: swap; src: url('guide/fonts/inter-tight-latin-500-normal.woff2') format('woff2'); }}
@font-face {{ font-family: 'JetBrains Mono'; font-style: normal; font-weight: 400; font-display: swap; src: url('guide/fonts/jetbrains-mono-latin-400-normal.woff2') format('woff2'); }}
@font-face {{ font-family: 'JetBrains Mono'; font-style: normal; font-weight: 500 600; font-display: swap; src: url('guide/fonts/jetbrains-mono-latin-500-normal.woff2') format('woff2'); }}
:root {{
  --font-display: 'Fraunces', Georgia, serif;
  --font-body: 'Inter Tight', system-ui, sans-serif;
  --font-mono: 'JetBrains Mono', ui-monospace, monospace;
  --bg: #f4ede1;
  --surface: #fbf8f2;
  --sand: #ece4d5;
  --line: #dccfba;
  --ink: #211a16;
  --muted: #54493f;
  --control: #8f7d69;
  --espresso: #3a2e26;
  --peach: #e3b98f;
  --rust: #9b4019;
}}
</style>
  <link rel="stylesheet" href="reader.css">
</head>
<body>
  <nav class="sd-nav">
    <div class="sd-brand"><a href="earlier-index.html">{esc(meta["short_title"])}</a></div>
    <div>
      <a href="earlier-index.html">Start</a>
      <a href="experiments.html">Python Experiments</a>
      <a href="earlier-sources.html">Pinned Sources</a>
      <button class="sd-btn" id="themeToggle" type="button">Theme</button>
    </div>
  </nav>
  {body}
  <footer class="sd-footer">
    <div class="sd-wrap">
      <strong>{esc(meta["title"])}</strong> · Source-pinned first-principles research lab.
      All draft concepts remain <code>draft_awaiting_meaning_review</code> (<code>claims_allowed: false</code>) until human Meaning Review.
    </div>
  </footer>
  <script>
    (function () {{
      var btn = document.getElementById("themeToggle");
      var saved = localStorage.getItem("sd-theme");
      if (saved === "dark") document.documentElement.setAttribute("data-theme", "dark");
      btn.addEventListener("click", function () {{
        var cur = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
        document.documentElement.setAttribute("data-theme", cur);
        localStorage.setItem("sd-theme", cur);
      }});
    }})();
  </script>
</body>
</html>
"""


def pipeline_svg(packet_count: int, exp_count: int) -> str:
    return f"""<svg class="sd-svg" viewBox="0 0 1160 220" role="img" aria-label="How Every Concept Connects Evidence to First Principles">
  <rect x="0" y="0" width="1160" height="220" fill="none"/>
  <g font-family="system-ui, sans-serif" font-size="14">
    <rect x="28" y="45" width="240" height="120" rx="12" fill="none" stroke="currentColor" stroke-opacity="0.35"/>
    <text x="48" y="80" font-weight="700" fill="currentColor">1. Pinned Sources</text>
    <text x="48" y="106" fill="currentColor" opacity="0.8">Official lectures &amp; chapters</text>
    <text x="48" y="130" fill="currentColor" opacity="0.8">SHA-256 verified on disk</text>
    <line x1="268" y1="105" x2="318" y2="105" stroke="currentColor" stroke-opacity="0.45" stroke-width="2"/>
    <rect x="318" y="45" width="250" height="120" rx="12" fill="none" stroke="#b54524" stroke-width="2.5"/>
    <text x="338" y="80" font-weight="700" fill="#b54524">2. 5-Rung Why-Ladder</text>
    <text x="338" y="106" fill="currentColor" opacity="0.85">Plain-language concept guides</text>
    <text x="338" y="130" fill="currentColor" opacity="0.85">Everyday words to 6 limits</text>
    <line x1="568" y1="105" x2="618" y2="105" stroke="currentColor" stroke-opacity="0.45" stroke-width="2"/>
    <rect x="618" y="45" width="240" height="120" rx="12" fill="none" stroke="currentColor" stroke-opacity="0.35"/>
    <text x="638" y="80" font-weight="700" fill="currentColor">3. Python Experiments</text>
    <text x="638" y="106" fill="currentColor" opacity="0.8">Deterministic local runs</text>
    <text x="638" y="130" fill="currentColor" opacity="0.8">Measured local reruns</text>
    <line x1="858" y1="105" x2="908" y2="105" stroke="currentColor" stroke-opacity="0.45" stroke-width="2"/>
    <rect x="908" y="45" width="224" height="120" rx="12" fill="none" stroke="currentColor" stroke-opacity="0.35"/>
    <text x="928" y="80" font-weight="700" fill="currentColor">4. Meaning Review</text>
    <text x="928" y="106" fill="currentColor" opacity="0.8">Human gate + transfer</text>
    <text x="928" y="130" fill="currentColor" opacity="0.8">Verified concept map</text>
  </g>
</svg>"""


def bar_svg(title: str, bars: list[dict]) -> str:
    max_val = max((abs(float(b["value"])) for b in bars), default=1.0) or 1.0
    rows = []
    h = 56 + len(bars) * 44
    for idx, b in enumerate(bars):
        y = 44 + idx * 44
        w = max(8, int((abs(float(b["value"])) / max_val) * 500))
        color = "#b54524" if b.get("highlight") else "#5c534d"
        rows.append(
            f'<text x="16" y="{y + 18}" font-size="13" fill="currentColor">{esc(b["label"])}</text>'
            f'<rect x="270" y="{y}" width="{w}" height="24" rx="4" fill="{color}"/>'
            f'<text x="{280 + w}" y="{y + 17}" font-size="13" font-weight="700" fill="currentColor">{esc(b["display"])}</text>'
        )
    return f"""<svg class="sd-svg" viewBox="0 0 920 {h}" role="img" aria-label="{esc(title)}">
  <text x="16" y="24" font-family="system-ui, sans-serif" font-size="14" font-weight="700" fill="currentColor">{esc(title)}</text>
  <g font-family="system-ui, sans-serif">{''.join(rows)}</g>
</svg>"""


def main() -> int:
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    packets = []
    for p in sorted(PACKETS_DIR.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        data["_slug"] = re.sub(r"\brlvr\b", "verifiable-rl", p.stem)
        packets.append(data)

    exp_data = json.loads(EXP_SUMMARY.read_text(encoding="utf-8")) if EXP_SUMMARY.exists() else {"experiments": []}
    experiments = exp_data.get("experiments", [])
    limits = Counter(p["why_ladder"]["fundamental_limit"] for p in packets)

    SITE.mkdir(parents=True, exist_ok=True)
    (SITE / "reader.css").write_text(READER_CSS, encoding="utf-8")

    cards = []
    for p in packets:
        mml = p["mml"]
        cards.append(f"""<a class="sd-card" href="packet-{esc(p['_slug'])}.html">
  <span class="sd-pill">{esc(p['why_ladder']['fundamental_limit'])}</span>
  <h3>{esc(p['title'])}</h3>
  <p>{esc(mml['question_and_purpose'])}</p>
</a>""")

    index_body = f"""
  <header class="sd-hero">
    <div class="sd-wrap">
      <div class="sd-kicker">{esc(meta["institution"])} · {esc(meta["term"])}</div>
      <h1>{esc(meta["hero_question"])}</h1>
      <p class="sd-lead">{esc(meta["hero_answer"])}</p>
      <div class="sd-stats">
        <div class="sd-stat"><strong>Everyday Words</strong><span>Every concept starts with a plain puzzle</span></div>
        <div class="sd-stat"><strong>Physical Limits</strong><span>Fundamental limits behind every mechanism</span></div>
        <div class="sd-stat"><strong>Reproducible</strong><span>Deterministic local Python experiments</span></div>
        <div class="sd-stat"><strong>Source-Pinned</strong><span>Every claim tied to a hashed course file</span></div>
      </div>
    </div>
  </header>
  <main class="sd-wrap">
    <section class="sd-section">
      <h2>How Every Concept Connects Evidence to First Principles</h2>
      {pipeline_svg(len(packets), len(experiments))}
    </section>
    <section class="sd-section">
      <h2>Core Concepts (Everyday Words First)</h2>
      <div class="sd-grid">{''.join(cards)}</div>
    </section>
  </main>
"""
    (SITE / "earlier-index.html").write_text(page_shell("Start", meta, index_body), encoding="utf-8")

    for p in packets:
        wl = p["why_ladder"]
        mml = p["mml"]
        prov = p["provenance"]
        terms_html = "".join(
            f"<tr><td><strong>{esc(t['term'])}</strong></td><td>{esc(t['plain_meaning'])}</td></tr>"
            for t in mml["precise_terms"]
        )
        spans_html = "".join(f"<li><code>{esc(s)}</code></li>" for s in mml["evidence"]["source_spans"])
        pkt_body = f"""
  <header class="sd-hero">
    <div class="sd-wrap">
      <div class="sd-kicker">{esc(p["id"])} · {esc(wl["fundamental_limit"])}</div>
      <h1>{esc(p["title"])}</h1>
      <p class="sd-lead">{esc(mml["question_and_purpose"])}</p>
    </div>
  </header>
  <main class="sd-wrap">
    <section class="sd-section">
      <h2>Layer 1 — Everyday Words First</h2>
      <div class="sd-box">
        <p><strong>Everyday words:</strong> {esc(", ".join(mml["everyday_words"]))}</p>
        <p>{esc(mml["layer_1_plain_answer"])}</p>
        <p><strong>What flips the answer:</strong> {esc(mml["answer_changing_condition"])}</p>
      </div>
    </section>
    <section class="sd-section">
      <h2>5-Rung Why-Ladder</h2>
      <div class="sd-box">
        <div class="sd-rung"><div class="sd-rung-label">1. What Changed</div><p>{esc(wl["what_changed"])}</p></div>
        <div class="sd-rung"><div class="sd-rung-label">2. Why It Helps (Mechanism)</div><p>{esc(wl["why_it_helps"])}</p></div>
        <div class="sd-rung"><div class="sd-rung-label">3. Why That Matters ({esc(wl["fundamental_limit"])})</div><p>{esc(wl["why_that_matters"])}</p></div>
        <div class="sd-rung"><div class="sd-rung-label">4. Simple Picture</div><p>{esc(wl["simple_picture"])}</p></div>
        <div class="sd-rung"><div class="sd-rung-label">5. Disproof Test</div><p>{esc(wl["disproof_test"])}</p></div>
      </div>
    </section>
    <section class="sd-section">
      <h2>Layer 2 — Analogy, Boundary &amp; Transfer</h2>
      <div class="sd-box">
        <p><strong>Familiar situation:</strong> {esc(mml["familiar_situation"])}</p>
        <p><strong>What the analogy does not preserve:</strong> {esc(mml["what_analogy_does_not_preserve"])}</p>
        <p><strong>Unfamiliar transfer puzzle:</strong> {esc(mml["transfer"]["unfamiliar_puzzle"])}</p>
        <p><strong>Same mechanism:</strong> {esc(mml["transfer"]["same_mechanism_note"])}</p>
        <p><strong>Strong answer:</strong> {esc(mml["rubric"]["strong"])}</p>
        <p><strong>Partial answer:</strong> {esc(mml["rubric"]["partial"])}</p>
        <p><strong>Misconception:</strong> {esc(mml["rubric"]["misconception"])}</p>
      </div>
    </section>
    <section class="sd-section">
      <h2>Layer 3 — Precise Terms &amp; Pinned Provenance</h2>
      <div class="sd-box">
        <table class="sd-table"><thead><tr><th>Term</th><th>Plain Meaning</th></tr></thead><tbody>{terms_html}</tbody></table>
        <p style="margin-top:1rem;"><strong>Pinned source:</strong> <code>{esc(prov["source"])}</code> (SHA-256: <code>{esc(prov["sha256"][:16])}...</code>, scope: <code>{esc(prov["inspection_scope"])}</code>)</p>
        <p><strong>Review gate:</strong> <code>{esc(p["review_status"])}</code> (<code>claims_allowed: {str(p["claims_allowed"]).lower()}</code>)</p>
        <p><strong>Evidence boundaries:</strong> {esc(mml["evidence"]["evidence_boundaries"])}</p>
        <ul>{spans_html}</ul>
      </div>
    </section>
  </main>
"""
        (SITE / f"packet-{p['_slug']}.html").write_text(page_shell(p["title"], meta, pkt_body), encoding="utf-8")

    exp_blocks = []
    for ex in experiments:
        exp_blocks.append(f"""<div class="sd-box">
  <span class="sd-pill">{esc(ex["limit"])}</span>
  <h3>{esc(ex["title"])}</h3>
  <p>{esc(ex["finding"])}</p>
  {bar_svg(ex["chart_title"], ex["bars"])}
</div>""")
    exp_body = f"""
  <header class="sd-hero">
    <div class="sd-wrap">
      <div class="sd-kicker">Deterministic Pure-Python Experiments</div>
      <h1>Testing the Core Mechanisms in Plain Python</h1>
      <p class="sd-lead">Measured local reruns testing the core quantitative mechanisms behind {esc(meta["short_title"])}.</p>
    </div>
  </header>
  <main class="sd-wrap"><section class="sd-section">{''.join(exp_blocks)}</section></main>
"""
    (SITE / "experiments.html").write_text(page_shell("Python Experiments", meta, exp_body), encoding="utf-8")

    src_rows = []
    for p in packets:
        prov = p["provenance"]
        src_rows.append(
            f"<tr><td>{esc(p['id'])}</td><td><code>{esc(prov['source'])}</code></td>"
            f"<td><code>{esc(prov['sha256'][:16])}...</code></td><td>{esc(p['review_status'])}</td></tr>"
        )
    src_body = f"""
  <header class="sd-hero">
    <div class="sd-wrap">
      <div class="sd-kicker">Verified Course Sources</div>
      <h1>Pinned Sources &amp; Review Gate</h1>
      <p class="sd-lead">Official course URL: <a style="color:#f7c7a9" href="{esc(meta['official_url'])}">{esc(meta['official_url'])}</a></p>
    </div>
  </header>
  <main class="sd-wrap"><section class="sd-section">
    <table class="sd-table">
      <thead><tr><th>Concept ID</th><th>Pinned Local Source</th><th>SHA-256</th><th>Review Status</th></tr></thead>
      <tbody>{''.join(src_rows)}</tbody>
    </table>
  </section></main>
"""
    (SITE / "earlier-sources.html").write_text(page_shell("Pinned Sources", meta, src_body), encoding="utf-8")

    manifest = {"files": {}}
    for f in sorted(SITE.glob("*")):
        if f.is_file() and f.name != "manifest.json":
            manifest["files"][f.name] = sha256_file(f)
    (SITE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Built Signal Desk site in {SITE} ({len(manifest['files'])} top-level files, {len(packets)} packets)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
