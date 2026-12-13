"""Look of the "Hit or Miss" app: page styles and the small HTML pieces app.py shows.

Every function returns an HTML string for show(). Nothing here knows about the
model. The picture is an archery target with ten rings, so one ring is 10% of
probability: the closer the dart is to the middle, the higher the chance.
Blue = increases the probability, red = decreases it (readable for colour-blind people).
"""

import math
from html import escape

import streamlit as st

STYLES = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bagel+Fat+One&display=swap');
:root { --ink:#23102e; --soft:#665749; --line:#ece3d2; --up:#2455e0; --down:#e0323c; --fat:'Bagel Fat One','Arial Rounded MT Bold',sans-serif; }
.stApp { text-rendering:optimizeLegibility; -webkit-font-smoothing:antialiased; }
.block-container { max-width:1200px; padding-top:2.5rem; padding-bottom:4rem; }
[data-testid="stHeader"] { background:transparent; }

.title { font-family:var(--fat); font-size:clamp(3.6rem,8.5vw,6rem); line-height:.88; }
.title svg { width:.62em; height:.62em; vertical-align:-.04em; margin:0 .02em; }
.stMarkdown p.tagline { font-size:1.25rem; font-weight:600; margin:0; padding:1rem 0 .75rem; }

/* form */
[data-testid="stWidgetLabel"] p { font-weight:600; }
button[data-variant="pills"] { background:#fff; border:0; padding:.35rem .68rem; min-height:36px; }
button[data-variant="pills"] p { font-size:.95rem; font-weight:600; }
button[data-variant="pills"][aria-checked="true"] { background:var(--ink) !important; }
button[data-variant="pills"][aria-checked="true"] p { color:#fff !important; }
[data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"] { display:none; }
[data-testid="stNumberInput"] input { font-size:1.15rem; font-weight:700; }
[data-testid="stExpander"] details { background:transparent; border:0; }
[data-testid="stExpander"] summary { padding-left:0; font-weight:600; }
[data-testid="stLayoutWrapper"]:has(> .st-key-actions) { position:sticky; bottom:0; z-index:5; }
.st-key-actions { background:#efdfc0; padding:.6rem 0; }
.st-key-predict button { min-height:56px; }
.st-key-predict button p { font-family:var(--fat); font-size:1.45rem; }
.st-key-load_sample button { min-height:56px; background:transparent; border:2.5px solid var(--ink); }
.st-key-load_sample button p { font-weight:700; }

/* the prediction */
.result { display:grid; grid-template-columns:minmax(0,1.45fr) minmax(0,1fr); align-items:center; gap:.5rem; }
.result svg { width:100%; height:auto; display:block; overflow:visible; }
.result .word { font-family:var(--fat); font-size:clamp(2.9rem,4.4vw,3.5rem); line-height:.95; }
.result .chance { font-size:1.35rem; font-weight:700; line-height:1.25; margin:.6rem 0 .35rem; }
.result p { margin:0; line-height:1.4; }
.dart { animation:fly .5s cubic-bezier(.3,.1,.3,1) both; }
@keyframes fly { from { transform:translate(260px,-230px); opacity:0; } 70% { transform:none; opacity:1; } 80% { transform:rotate(2deg); } 90% { transform:rotate(-1deg); } to { transform:none; } }
@media (prefers-reduced-motion:reduce) { .dart { animation:none; } }

/* the white sheet with the reasons */
.st-key-why { background:#fff; border-radius:28px; padding:1rem 1.75rem 1.75rem; }
.stTabs [role="tablist"] { gap:1.6rem; border-bottom:0; }
.stTabs [role="tab"] { min-height:48px; }
.stTabs [role="tab"] p { font-size:1.08rem; font-weight:700; color:var(--soft); }
.stTabs [role="tab"][aria-selected="true"] p { color:var(--ink); }
.stTabs .react-aria-SelectionIndicator { height:5px; border-radius:5px; background:var(--ink); }
.say { font-size:1.15rem; font-weight:500; line-height:1.45; margin:.25rem 0 1rem; }
.small { color:var(--soft); margin:.75rem 0 0; }

.sides { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:1.5rem; }
.sides h4 { font-family:var(--fat); font-weight:400; font-size:1.45rem; color:var(--c); margin:0 0 .35rem; padding:0; }
.sides p { margin:0 0 .55rem; line-height:1.25; font-weight:600; }
.sides p span { display:block; font-weight:400; color:var(--soft); }
.trust { border-top:2px solid var(--line); margin-top:1rem; padding-top:1rem; }
.trust h4 { font-size:1.05rem; font-weight:800; margin:0 0 .4rem; padding:0; }
.trust ul { margin:0; padding-left:1.1rem; }
.trust li { margin:0 0 .3rem; font-size:1rem; }

.bars { display:grid; gap:.55rem; margin:0 0 1.25rem; }
.row { display:grid; grid-template-columns:minmax(0,14rem) minmax(0,1fr) 3.2rem; align-items:center; gap:.9rem; }
.row .name { font-size:.98rem; font-weight:600; line-height:1.2; }
.row .name em { font-style:normal; font-weight:400; color:var(--soft); }
.row .track { position:relative; height:20px; background:linear-gradient(var(--ink),var(--ink)) center/2px 100% no-repeat; }
.row .track i { position:absolute; top:0; bottom:0; }
.row .num { text-align:right; font-weight:700; font-variant-numeric:tabular-nums; }
.row.heads { font-size:.95rem; font-weight:700; }
.row.heads .track { height:auto; display:flex; justify-content:space-between; background:none; }
.row.rest .name { font-weight:400; color:var(--soft); }

.tiles { display:grid; grid-template-columns:repeat(auto-fit,minmax(7.2rem,1fr)); gap:1rem 1.25rem; border-top:2px solid var(--line); padding-top:1rem; }
.tiles b { display:block; font-size:1.5rem; font-weight:800; line-height:1.15; font-variant-numeric:tabular-nums; }
.tiles span { display:block; font-size:.95rem; font-weight:600; line-height:1.25; }
.tiles small { display:block; font-size:.88rem; color:var(--soft); line-height:1.3; margin-top:.15rem; }

.podium { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:.5rem 1.25rem; margin:0 0 1.25rem; }
.podium h4 { font-size:1.05rem; font-weight:800; margin:0; padding:0; }
.podium .pick { padding:.55rem .85rem; border-radius:12px; background:#f7f1e5; font-weight:600; line-height:1.25; }
.podium .pick.both { background:#ffd21f; }

@media (max-width:640px) {
  .block-container { padding:3.25rem 1rem 3rem; }
  button[data-variant="pills"] { padding:.35rem .55rem; }
  .result { grid-template-columns:minmax(0,1fr); justify-items:center; text-align:center; }
  .result svg { max-width:330px; }
  .st-key-why { padding:.5rem 1rem 1.25rem; border-radius:20px; }
  .stTabs [role="tablist"] { gap:1.05rem; }
  .stTabs [role="tab"] p { font-size:.98rem; }
  .row { grid-template-columns:minmax(0,1fr) 3.2rem; gap:.15rem .75rem; }
  .row .name { grid-column:1 / -1; }
  .row.heads .name { display:none; }
  .stColumn .stHorizontalBlock { flex-wrap:nowrap; gap:.75rem; }
  .stColumn .stColumn { min-width:0 !important; flex:1 1 0 !important; }
}
</style>
"""

RINGS = ["#ffffff", "#23102e", "#2b6bff", "#f0323c", "#ffd21f"]  # outside to middle, two rings per colour
RADIUS = 190
DART_ANGLE = math.radians(-35)  # the dart always lands towards the upper right


def show(html: str) -> None:
    """Put an HTML string on the page."""
    st.markdown(html, unsafe_allow_html=True)


def _rings() -> str:
    """The ten rings of the target, centred on (0, 0)."""
    svg = ""
    for band, colour in enumerate(RINGS):
        outer = RADIUS * (1 - band / 5)
        line = "#ffffff" if band in (1, 2, 3) else "#23102e"
        svg += (f'<circle r="{outer:.0f}" fill="{colour}"/>'
                f'<circle r="{outer - RADIUS / 10:.0f}" fill="none" stroke="{line}" stroke-width="1.5" opacity=".45"/>')
    return svg


def title() -> str:
    """'Hit or Miss', with a small target as the letter o."""
    target = f'<svg viewBox="-190 -190 380 380" aria-hidden="true">{_rings()}</svg>'
    # Not an <h1>: Streamlit adds a hidden link to those, which leaves a gap below the title.
    return f'<div class="title" role="heading" aria-level="1" aria-label="Hit or Miss">Hit<br>{target}r Miss</div>'


def result(probability: float, prediction: str, shares: int) -> str:
    """The target with the dart where the probability puts it, and the result in words."""
    distance = RADIUS * (1 - probability)
    x, y = distance * math.cos(DART_ANGLE), distance * math.sin(DART_ANGLE)
    dart = ('<path d="M0 0H34" stroke="#23102e" stroke-width="4" stroke-linecap="round"/>'
            '<path d="M32 0H88" stroke="#23102e" stroke-width="14" stroke-linecap="round"/>'
            '<path d="M88 0H140" stroke="#23102e" stroke-width="6"/>'
            '<path d="M118 0L146 -30H182L160 0Z" fill="#12b795"/><path d="M118 0L146 30H182L160 0Z" fill="#0c8f75"/>')
    return (
        f'<div class="result"><svg viewBox="-200 -235 480 500" role="img" '
        f'aria-label="Dart on a target: {probability:.0%} probability of being popular">'
        '<path d="M-95 130L-135 255M95 130L135 255" stroke="#23102e" stroke-width="16" stroke-linecap="round"/>'
        f'{_rings()}<circle r="{RADIUS / 2:.0f}" fill="none" stroke="#ffffff" stroke-width="5" stroke-dasharray="3 11" stroke-linecap="round"/>'
        f'<g transform="translate({x:.1f} {y:.1f})"><g class="dart">'
        f'<g transform="translate(5 12) rotate(-42)" opacity=".18">{dart}</g><g transform="rotate(-42)">{dart}</g></g></g></svg>'
        f'<div><p><b>Prediction: </b></p><div class="word">{escape(prediction)}</div>'
        f'<div class="chance">{probability:.0%} probability of {shares:,}+ shares</div>'
        f'<p>Popular {probability:.1%}<br>Not popular {1 - probability:.1%}</p>'
        '<p class="small">Closer to the centre means a higher probability. The dotted ring marks 50%.</p></div></div>'
    )


def points(value: float) -> str:
    """Effect on the probability in percentage points, e.g. 0.082 -> '+8.2'."""
    return f"{value * 100:+.1f}".replace("-", "−")


def bars(rows: list[tuple[str, str, float]], rest: float | None = None) -> str:
    """Bars for (name, value, effect) rows; `rest` adds one row for all other features."""
    longest = max(abs(effect) for effect in [e for _, _, e in rows] + [rest or 0])
    html = ('<div class="bars"><div class="row heads"><div class="name"></div><div class="track">'
            '<span style="color:var(--down)">Decreases</span><span style="color:var(--up)">Increases</span></div><div class="num">% pts</div></div>')
    for name, value, effect in rows:
        html += _bar_row(f"{escape(name)} <em>{escape(value)}</em>", effect, longest)
    if rest is not None:
        html += _bar_row("All other features", rest, longest, "rest")
    return html + "</div>"


def _bar_row(name_html: str, effect: float, longest: float, css_class: str = "") -> str:
    width = 50 * abs(effect) / longest if longest else 0
    side, colour, shape = ("left", "--up", "0 6px 6px 0") if effect > 0 else ("right", "--down", "6px 0 0 6px")
    return (f'<div class="row {css_class}"><div class="name">{name_html}</div><div class="track">'
            f'<i style="{side}:50%;width:{width:.1f}%;background:var({colour});border-radius:{shape}"></i></div>'
            f'<div class="num">{points(effect)}</div></div>')


def tiles(items: list[tuple[str, str, str]]) -> str:
    """Key numbers as (name, number, short meaning)."""
    return '<div class="tiles">' + "".join(
        f"<div><b>{escape(value)}</b><span>{escape(name)}</span><small>{escape(meaning)}</small></div>"
        for name, value, meaning in items) + "</div>"


def podium(shap_names: list[str], lime_names: list[str]) -> str:
    """Both top-3 lists side by side; features in both lists are yellow."""
    html = '<div class="podium"><h4>SHAP</h4><h4>LIME</h4>'
    for rank, (shap_name, lime_name) in enumerate(zip(shap_names, lime_names), 1):
        for name, other in ((shap_name, lime_names), (lime_name, shap_names)):
            html += f'<div class="pick{" both" if name in other else ""}">{rank}. {escape(name)}</div>'
    return html + "</div>"


def sides(up: list[tuple[str, str]], down: list[tuple[str, str]]) -> str:
    """The strongest features that increase and decrease the probability, in two columns."""
    def column(heading: str, colour: str, items: list[tuple[str, str]]) -> str:
        lines = "".join(f"<p>{escape(name)}<span>{escape(value)}</span></p>" for name, value in items)
        return f'<div style="--c:var({colour})"><h4>{heading}</h4>{lines or "<p>None</p>"}</div>'

    return f'<div class="sides">{column("Increases", "--up", up)}{column("Decreases", "--down", down)}</div>'
