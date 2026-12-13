"""Look of the Streamlit app: page styles and the small HTML pieces app.py shows.

Every function returns an HTML string for show(). Nothing here knows about the
model. Colours: yellow = the answer, blue = raises the chance, red = lowers it
(blue and red stay apart for colour-blind readers).
"""

from html import escape

import streamlit as st

STYLES = """
<style>
:root { --ink:#111; --soft:#5a5a5a; --line:#d9d9d9; --answer:#ffd60a; --up:#1b5fd0; --down:#d6402b; }
.block-container { max-width:1240px; padding-top:4.25rem; padding-bottom:4rem; }
h1 { font-weight:800 !important; letter-spacing:-.025em !important; line-height:1.05 !important; padding:0 !important; }
.lede { font-size:1.05rem; color:var(--soft); margin:.5rem 0 1.25rem; max-width:60ch; }
.side { font-size:1.15rem; font-weight:800; margin:0; }

/* tabs: large and easy to hit */
.stTabs [role="tablist"] { gap:1.75rem; border-bottom:2px solid var(--ink); }
.stTabs [role="tab"] { min-height:48px; }
.stTabs [role="tab"] p { font-size:1.05rem; font-weight:600; }
.stTabs [role="tab"][aria-selected="true"] p { font-weight:800; }
.stTabs .react-aria-SelectionIndicator { height:6px; background:var(--ink); }
.stExpander .stTabs [role="tablist"] { gap:1rem; border-bottom-width:1px; }
.stExpander .stTabs [role="tab"] p { font-size:.9rem; }
.stExpander .stTabs .react-aria-SelectionIndicator { height:3px; }

/* the answer */
.answer { background:var(--answer); color:var(--ink); padding:1.5rem 1.75rem 1.25rem; }
.answer .top { display:flex; flex-wrap:wrap; align-items:flex-end; gap:.25rem 1.5rem; }
.answer .big { font-size:clamp(4.5rem,10vw,7.5rem); font-weight:800; line-height:.82; letter-spacing:-.06em; }
.answer .big small { font-size:.5em; letter-spacing:0; }
.answer .said { flex:1 1 15rem; }
.answer .verdict { font-size:1.5rem; font-weight:800; line-height:1.15; }
.answer .chance { font-size:1rem; line-height:1.35; }
.answer .scale { position:relative; height:18px; background:#fff; margin:1.5rem 0 .5rem; }
.answer .scale i { position:absolute; inset:0 auto 0 0; background:var(--ink); }
.answer .scale b { position:absolute; left:50%; top:-6px; bottom:-6px; width:2px; background:var(--ink); outline:2px solid var(--answer); }
.answer .ends { display:flex; justify-content:space-between; font-size:.95rem; font-weight:600; }

/* bars that push left (lowers) or right (raises) */
.key { display:flex; flex-wrap:wrap; gap:.25rem 1.25rem; font-size:.9rem; margin:.25rem 0 .75rem; }
.key span::before { content:""; display:inline-block; width:.8em; height:.8em; margin-right:.4em; background:var(--c); }
.bars { display:grid; gap:.5rem; margin-bottom:1.25rem; }
.row { display:grid; grid-template-columns:minmax(0,15rem) minmax(0,1fr) 3.5rem; align-items:center; gap:.9rem; }
.row .name { font-size:.92rem; line-height:1.25; }
.row .name em { font-style:normal; color:var(--soft); white-space:nowrap; }
.row .track { position:relative; height:18px; background:linear-gradient(var(--ink),var(--ink)) center/1px 100% no-repeat; }
.row .track i { position:absolute; top:1px; bottom:1px; }
.row .num { text-align:right; font-weight:600; font-variant-numeric:tabular-nums; }
.row.rest .name { color:var(--soft); }

/* number tables */
.facts { width:100%; border-collapse:collapse; font-size:.95rem; margin:0 0 1rem; }
.facts th, .facts td { border:0; border-top:1px solid var(--line); padding:.55rem .5rem .55rem 0; text-align:left; font-weight:400; vertical-align:top; }
.facts td.v { font-weight:800; white-space:nowrap; font-variant-numeric:tabular-nums; }
.facts td.m { color:var(--soft); }
.facts thead th { border-top:0; font-weight:800; }
.facts mark { background:var(--answer); color:var(--ink); padding:.05rem .3rem; }

/* plain words */
.words { font-size:1.1rem; line-height:1.5; max-width:62ch; }
.pushes { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:1.5rem; margin:1.25rem 0; }
.pushes h4 { font-size:1rem; font-weight:800; margin:0 0 .5rem; padding:0 0 .4rem; border-bottom:5px solid var(--c); }
.pushes p { margin:0 0 .5rem; line-height:1.35; }
.pushes p span { color:var(--soft); }

@media (max-width:640px) {
  .block-container { padding-top:3.75rem; padding-left:1rem; padding-right:1rem; }
  .stTabs [role="tablist"] { gap:1rem; }
  .stTabs [role="tab"] p { font-size:.95rem; }
  /* keep input pairs side by side, without the +/- buttons, so the form stays short */
  .stColumn .stHorizontalBlock { flex-wrap:nowrap; gap:.75rem; }
  .stColumn .stColumn { min-width:0 !important; flex:1 1 0 !important; }
  .stColumn .stColumn :is([data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"]) { display:none; }
  .answer { padding:1.25rem 1rem 1rem; }
  .row { grid-template-columns:minmax(0,1fr) 3.5rem; gap:.15rem .75rem; }
  .row .name { grid-column:1 / -1; }
  .facts td.m { font-size:.88rem; }
}
</style>
"""


def show(html: str) -> None:
    """Put an HTML string on the page."""
    st.markdown(html, unsafe_allow_html=True)


def points(value: float) -> str:
    """Effect on the probability in percentage points, e.g. 0.082 -> '+8.2'."""
    return f"{value * 100:+.1f}".replace("-", "−")


def answer(probability: float, verdict: str, sentence: str) -> str:
    """The yellow panel: chance of being popular, verdict and both class probabilities."""
    return (
        f'<div class="answer"><div class="top"><div class="big">{probability * 100:.0f}<small>%</small></div>'
        f'<div class="said"><div class="verdict">{escape(verdict)}</div><div class="chance">{escape(sentence)}</div></div></div>'
        f'<div class="scale" aria-hidden="true"><i style="width:{probability * 100:.1f}%"></i><b></b></div>'
        f'<div class="ends"><span>Popular {probability:.1%}</span><span>Not popular {1 - probability:.1%}</span></div></div>'
    )


def bars(rows: list[tuple[str, str, float]], rest: float | None = None) -> str:
    """Bars for (name, value, effect) rows; `rest` adds one row for all other features."""
    longest = max(abs(effect) for _, _, effect in rows + ([("", "", rest)] if rest is not None else []))
    html = ('<div class="key"><span style="--c:var(--down)">Lowers the chance</span>'
            '<span style="--c:var(--up)">Raises the chance</span><em>in percentage points</em></div><div class="bars">')
    for name, value, effect in rows:
        html += _bar_row(f"{escape(name)} <em>{escape(value)}</em>", effect, longest)
    if rest is not None:
        html += _bar_row("All other features together", rest, longest, "rest")
    return html + "</div>"


def _bar_row(name_html: str, effect: float, longest: float, css_class: str = "") -> str:
    width = 50 * abs(effect) / longest if longest else 0
    side, colour = ("left", "--up") if effect > 0 else ("right", "--down")
    return (f'<div class="row {css_class}"><div class="name">{name_html}</div>'
            f'<div class="track"><i style="{side}:50%;width:{width:.1f}%;background:var({colour})"></i></div>'
            f'<div class="num">{points(effect)}</div></div>')


def facts(rows: list[tuple[str, str, str]]) -> str:
    """Table of (name, number, short meaning)."""
    return '<table class="facts"><tbody>' + "".join(
        f'<tr><td>{escape(name)}</td><td class="v">{escape(value)}</td><td class="m">{escape(meaning)}</td></tr>'
        for name, value, meaning in rows) + "</tbody></table>"


def top_three(shap_names: list[str], lime_names: list[str]) -> str:
    """Both top-3 lists side by side; features in both lists are highlighted."""
    def cell(name: str, other: list[str]) -> str:
        return f"<td>{f'<mark>{escape(name)}</mark>' if name in other else escape(name)}</td>"

    rows = "".join(f"<tr><td>{rank}</td>{cell(s, lime_names)}{cell(l, shap_names)}</tr>"
                   for rank, (s, l) in enumerate(zip(shap_names, lime_names), 1))
    return f'<table class="facts"><thead><tr><th></th><th>SHAP</th><th>LIME</th></tr></thead><tbody>{rows}</tbody></table>'


def pushes(up: list[tuple[str, str]], down: list[tuple[str, str]]) -> str:
    """The strongest features raising and lowering the chance, in two columns."""
    def column(title: str, colour: str, items: list[tuple[str, str]]) -> str:
        lines = "".join(f"<p>{escape(name)} <span>{escape(value)}</span></p>" for name, value in items)
        return f'<div style="--c:var({colour})"><h4>{title}</h4>{lines or "<p>Nothing</p>"}</div>'

    return f'<div class="pushes">{column("Raises the chance", "--up", up)}{column("Lowers the chance", "--down", down)}</div>'
