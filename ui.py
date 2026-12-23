"""Styling and small HTML building blocks for the Streamlit app.

Kept separate from app.py so the page logic stays readable. Every value that
comes from the data (titles, genres) is escaped before it goes into HTML.
"""
from __future__ import annotations

import re
from html import escape

import pandas as pd

ACCENT = "#e0457b"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="st-"], .stApp, .stMarkdown, button, input, textarea, select {
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif !important;
}
.stApp {
  background:
    radial-gradient(900px 420px at 85% -120px, rgba(244, 114, 166, 0.16), transparent 70%),
    radial-gradient(700px 380px at -10% 0px, rgba(196, 181, 253, 0.18), transparent 70%),
    #fafafa;
}
.block-container { max-width: 1120px; padding-top: 2.4rem; padding-bottom: 3rem; }
header[data-testid="stHeader"] { background: transparent; }
h1, h2, h3, h4 { letter-spacing: -0.02em; color: #18181b; }

/* hero */
.mr-hero { margin: 0.4rem 0 1.6rem; }
.mr-pill {
  display: inline-flex; align-items: center; gap: 8px;
  padding: 6px 12px; border-radius: 999px;
  background: #fff; border: 1px solid #f3d1df; color: #9d174d;
  font-size: 0.78rem; font-weight: 600; letter-spacing: 0.01em;
  box-shadow: 0 1px 2px rgba(24, 24, 27, 0.04);
}
.mr-pill i { width: 7px; height: 7px; border-radius: 50%; background: #e0457b; display: inline-block; }
.mr-title {
  font-size: clamp(2.1rem, 4.6vw, 3.4rem); font-weight: 800; line-height: 1.05;
  letter-spacing: -0.035em; color: #18181b; margin: 14px 0 10px;
}
.mr-title span {
  background: linear-gradient(90deg, #ec4899, #a855f7);
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
.mr-sub { color: #52525b; font-size: 1.02rem; line-height: 1.6; max-width: 640px; margin: 0; }

/* stat cards */
.mr-stats { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin: 22px 0 6px; }
.mr-stat {
  background: #fff; border: 1px solid #ececf0; border-radius: 16px; padding: 14px 16px;
  box-shadow: 0 1px 2px rgba(24, 24, 27, 0.04);
}
.mr-stat b { display: block; font-size: 1.35rem; font-weight: 700; color: #18181b; letter-spacing: -0.02em; }
.mr-stat span { color: #71717a; font-size: 0.8rem; }
.mr-stat.accent b { color: #e0457b; }

/* tabs */
.stTabs [data-baseweb="tab-list"] {
  gap: 4px; background: #f4f4f5; padding: 4px; border-radius: 12px; width: fit-content;
}
.stTabs [data-baseweb="tab"] {
  height: 38px; padding: 0 16px; border-radius: 9px; color: #52525b; font-weight: 500;
}
.stTabs [aria-selected="true"] {
  background: #fff !important; color: #18181b !important;
  box-shadow: 0 1px 3px rgba(24, 24, 27, 0.08);
}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }

/* section headings and helper text */
.mr-h { font-size: 1.05rem; font-weight: 700; color: #18181b; margin: 6px 0 2px; }
.mr-note { color: #71717a; font-size: 0.86rem; margin: 0 0 12px; }
.mr-lead { color: #3f3f46; font-size: 0.95rem; line-height: 1.6; margin: 4px 0 14px; }

/* movie lists */
.mr-list { display: flex; flex-direction: column; gap: 8px; }
.mr-movie {
  display: grid; grid-template-columns: 38px 1fr auto; align-items: center; gap: 14px;
  background: #fff; border: 1px solid #ececf0; border-radius: 14px; padding: 12px 16px;
  transition: border-color 0.15s ease, transform 0.15s ease, box-shadow 0.15s ease;
}
.mr-movie:hover { border-color: #f3c4d6; transform: translateY(-1px); box-shadow: 0 6px 18px rgba(224, 69, 123, 0.08); }
.mr-rank { font-size: 0.8rem; font-weight: 700; color: #e0457b; font-variant-numeric: tabular-nums; }
.mr-name { font-weight: 600; color: #18181b; font-size: 0.95rem; line-height: 1.3; }
.mr-name small { color: #a1a1aa; font-weight: 500; margin-left: 6px; }
.mr-tags { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 6px; }
.mr-tag {
  font-size: 0.7rem; font-weight: 500; color: #71717a; background: #f4f4f5;
  padding: 2px 8px; border-radius: 999px;
}
.mr-score { text-align: right; min-width: 92px; }
.mr-score b { display: block; font-size: 1rem; font-weight: 700; color: #18181b; font-variant-numeric: tabular-nums; }
.mr-score span { font-size: 0.68rem; color: #a1a1aa; text-transform: uppercase; letter-spacing: 0.06em; }
.mr-bar { height: 4px; border-radius: 4px; background: #f4f4f5; margin-top: 6px; overflow: hidden; }
.mr-bar i { display: block; height: 100%; border-radius: 4px; background: linear-gradient(90deg, #f472a6, #a855f7); }
.mr-stars { color: #e0457b; letter-spacing: 1px; font-size: 0.9rem; }
.mr-stars em { color: #e4e4e7; font-style: normal; }

/* results */
.mr-table { width: 100%; border-collapse: separate; border-spacing: 0; background: #fff;
  border: 1px solid #ececf0; border-radius: 14px; overflow: hidden; font-size: 0.88rem; }
.mr-table th { text-align: left; font-weight: 600; color: #71717a; font-size: 0.74rem;
  text-transform: uppercase; letter-spacing: 0.05em; padding: 12px 14px; background: #fafafa;
  border-bottom: 1px solid #ececf0; }
.mr-table td { padding: 12px 14px; color: #27272a; border-bottom: 1px solid #f4f4f5; font-variant-numeric: tabular-nums; }
.mr-table tr:last-child td { border-bottom: none; }
.mr-table td.best { color: #be185d; font-weight: 700; }
.mr-cards { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }
.mr-card { background: #fff; border: 1px solid #ececf0; border-radius: 16px; padding: 16px 18px; }
.mr-card h4 { margin: 0 0 6px; font-size: 0.95rem; font-weight: 700; }
.mr-card p { margin: 0; color: #52525b; font-size: 0.88rem; line-height: 1.55; }

/* widgets */
.stSlider [role="slider"] { box-shadow: 0 0 0 4px rgba(224, 69, 123, 0.15); }
div[data-baseweb="input"], div[data-baseweb="select"] > div { border-radius: 12px !important; }
[data-testid="stSidebar"] { background: #fff; border-right: 1px solid #ececf0; }
.mr-empty {
  background: #fff; border: 1px dashed #f3c4d6; border-radius: 14px; padding: 22px;
  color: #71717a; font-size: 0.92rem; text-align: center;
}

/* footer */
.mr-foot { margin-top: 42px; padding-top: 18px; border-top: 1px solid #ececf0;
  display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap; color: #a1a1aa; font-size: 0.82rem; }
.mr-foot a { color: #71717a; text-decoration: none; margin-left: 16px; }
.mr-foot a:hover { color: #e0457b; }

@media (max-width: 760px) {
  .mr-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .mr-cards { grid-template-columns: 1fr; }
  .mr-movie { grid-template-columns: 28px 1fr; }
  .mr-score { grid-column: 2; text-align: left; }
}
</style>
"""

_ARTICLE = re.compile(r"^(.*), (The|A|An|Les|La|Le|Il|Das|Der|Die|El|L')$")
_YEAR = re.compile(r"^(.*?)\s*\((\d{4})\)\s*$")


def split_title(raw: str) -> tuple[str, str]:
    """'American President, The (1995)' -> ('The American President', '1995')."""
    raw = str(raw).strip()
    year = ""
    m = _YEAR.match(raw)
    if m:
        raw, year = m.group(1), m.group(2)
    m = _ARTICLE.match(raw)
    if m:
        sep = "" if m.group(2).endswith("'") else " "
        raw = f"{m.group(2)}{sep}{m.group(1)}"
    return raw, year


def _tags(genres: str) -> str:
    parts = [g.strip() for g in str(genres or "").split(",") if g.strip()]
    return "".join(f'<span class="mr-tag">{escape(g)}</span>' for g in parts[:4])


def _name(raw_title: str) -> str:
    title, year = split_title(raw_title)
    year_html = f"<small>{escape(year)}</small>" if year else ""
    return f'<div class="mr-name">{escape(title)}{year_html}</div>'


def stars(rating: float) -> str:
    n = max(0, min(5, int(round(float(rating)))))
    return f'<span class="mr-stars">{"★" * n}<em>{"★" * (5 - n)}</em></span>'


def movie_row(rank: int, raw_title: str, genres: str, right_html: str) -> str:
    return (f'<div class="mr-movie"><div class="mr-rank">{rank:02d}</div>'
            f'<div>{_name(raw_title)}<div class="mr-tags">{_tags(genres)}</div></div>'
            f'<div class="mr-score">{right_html}</div></div>')


def score_block(value: float, label: str, fraction: float) -> str:
    pct = max(0.0, min(1.0, float(fraction))) * 100
    return (f"<b>{value:.2f}</b><span>{escape(label)}</span>"
            f'<div class="mr-bar"><i style="width:{pct:.0f}%"></i></div>')


def movie_list(rows: list[str]) -> str:
    return f'<div class="mr-list">{"".join(rows)}</div>'


def hero(n_ratings: int, n_users: int, n_movies: int, rmse_gain: float) -> str:
    gain_html = (f'<div class="mr-stat accent"><b>{rmse_gain:.0f}%</b><span>lower error than the baseline</span></div>'
                 if rmse_gain > 0 else '<div class="mr-stat accent"><b>NeuMF</b><span>hybrid model</span></div>')
    return f"""
<div class="mr-hero">
  <span class="mr-pill"><i></i> Recommender system · MovieLens 100K</span>
  <div class="mr-title">Find films you'll <span>actually love</span></div>
  <p class="mr-sub">A hybrid recommender that blends matrix factorisation with a neural network
  (NeuMF). Pick a viewer or a few favourite films and see what the model suggests.</p>
  <div class="mr-stats">
    <div class="mr-stat"><b>{n_ratings:,}</b><span>ratings</span></div>
    <div class="mr-stat"><b>{n_users:,}</b><span>users</span></div>
    <div class="mr-stat"><b>{n_movies:,}</b><span>movies</span></div>
    {gain_html}
  </div>
</div>"""


def results_table(df, lower_better: set[str]) -> str:
    """Render the results DataFrame, highlighting the best value in each metric column."""
    cols = list(df.columns)
    best = {}
    for c in cols[1:]:
        best[c] = df[c].min() if c in lower_better else df[c].max()
    head = "".join(f"<th>{escape(str(c))}</th>" for c in cols)
    body = []
    for _, r in df.iterrows():
        cells = [f"<td><b>{escape(str(r[cols[0]]))}</b></td>"]
        for c in cols[1:]:
            if pd.isna(r[c]):  # e.g. BPR has no RMSE: it scores rankings, not star ratings
                cells.append('<td class="na">–</td>')
                continue
            cls = ' class="best"' if r[c] == best[c] else ""
            cells.append(f"<td{cls}>{r[c]:.3f}</td>")
        body.append(f"<tr>{''.join(cells)}</tr>")
    return f'<table class="mr-table"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def footer(repo_url: str, portfolio_url: str) -> str:
    return (f'<div class="mr-foot"><span>Data: MovieLens 100K from GroupLens</span>'
            f'<span><a href="{escape(portfolio_url)}" target="_blank">Shraddha Reddy\'s portfolio</a>'
            f'<a href="{escape(repo_url)}" target="_blank">Code on GitHub</a></span></div>')
