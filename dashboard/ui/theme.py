"""Brand styling for the fictional Fablestay Hotels demo."""

from base64 import b64encode
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import streamlit as st

BRAND_PRIMARY = "#2F5D8A"
BRAND_DARK = "#1E2F45"
BRAND_ACCENT = "#F2E3C6"
BRAND_LIGHT = "#E3EAF2"
NEUTRAL_WHITE = "#FFFFFF"

HEADLINE_FONT = "'Candara', Candara, Optima, sans-serif"
BODY_FONT = "'Calibri', Calibri, Carlito, sans-serif"

# Beside this module, not three folders up: a deploy that misses it is a deploy bug,
# and keeping it inside the package means there is only one path to get right.
LOGO = Path(__file__).resolve().parent / "assets" / "logo.png"
DASHBOARD_DIR = Path(__file__).resolve().parents[1]


def build_stamp() -> str:
    """Newest dashboard source file. Shows at a glance whether a restart picked up edits."""
    try:
        newest = max(f.stat().st_mtime for f in DASHBOARD_DIR.rglob("*.py"))
    except ValueError:
        return "unknown"
    return datetime.fromtimestamp(newest).strftime("%d %b %Y %H:%M")

CSS = f"""
<style>
  html, body, [class*="css"], [data-testid="stMarkdownContainer"] {{
      font-family: {BODY_FONT};
  }}
  h1, h2, h3, h4, h5, h6,
  [data-testid="stMarkdownContainer"] h1,
  [data-testid="stMarkdownContainer"] h2,
  [data-testid="stMarkdownContainer"] h3,
  [data-testid="stMarkdownContainer"] h4 {{
      font-family: {HEADLINE_FONT};
      color: {BRAND_PRIMARY};
  }}
  [data-testid="stSidebar"] {{ display: none; }}

  /* Streamlit's toolbar is fixed to the top and draws above everything, so it kept
     covering the frozen table headers. Its real height cannot be set reliably - the
     toolbar inside it overflows whatever the parent is given - so it is hidden and the
     offset becomes zero. Nothing left to guess.
     To bring it back: drop the display rule and set --dor-top to its measured height. */
  header[data-testid="stHeader"] {{ display: none; }}
  :root {{ --dor-top: 0rem; }}
  div.block-container {{ padding-top: 1.25rem; }}

  button[data-testid="stBaseButton-primary"] {{
      background-color: {BRAND_PRIMARY} !important;
      border-color: {BRAND_PRIMARY} !important;
      color: {NEUTRAL_WHITE} !important;
  }}
  button[data-testid="stBaseButton-primary"]:hover,
  button[data-testid="stBaseButton-primary"]:focus {{
      background-color: {BRAND_DARK} !important;
      border-color: {BRAND_DARK} !important;
  }}
  button[data-testid="stBaseButton-secondary"]:focus,
  button[data-testid="stBaseButton-secondary"]:active {{
      border-color: {BRAND_PRIMARY} !important;
      box-shadow: 0 0 0 0.2rem rgba(47, 93, 138, 0.35) !important;
  }}

  /* Tabs were reading as one solid block; give each its own card. */
  [data-baseweb="tab-list"] {{
      gap: 0.35rem; border-bottom: 2px solid {BRAND_PRIMARY}; padding-bottom: 0;
      flex-wrap: wrap;
  }}
  [data-baseweb="tab"] {{
      background-color: {NEUTRAL_WHITE};
      border: 1px solid #C6D0DC; border-bottom: none;
      border-radius: 6px 6px 0 0; padding: 0.4rem 0.9rem; margin-bottom: 0;
      color: {BRAND_DARK};
  }}
  [data-baseweb="tab"]:hover {{ background-color: #F3F6FA; }}
  [data-baseweb="tab"][aria-selected="true"] {{
      background-color: {BRAND_PRIMARY};
      border-color: {BRAND_PRIMARY};
      color: {NEUTRAL_WHITE};
      font-weight: 600;
  }}
  [data-baseweb="tab"][aria-selected="true"] p {{ color: {NEUTRAL_WHITE}; }}
  [data-baseweb="tab-highlight"] {{ background-color: {BRAND_PRIMARY}; }}

  [data-testid="stMetric"] {{
      background-color: {BRAND_LIGHT};
      border-left: 4px solid {BRAND_PRIMARY};
      border-radius: 4px;
      padding: 0.6rem 0.9rem;
  }}
  [data-testid="stMetricLabel"] {{ color: {BRAND_DARK}; }}

  /* Streamlit's stock red accent: nothing should render in it. */
  [data-baseweb="tab-highlight"] {{ background-color: {BRAND_DARK} !important; }}

  /* Scoped to Streamlit's own tables: the DOR tables style their own headers and this
     rule was overriding them, leaving white text on a pale background. */
  [data-testid="stDataFrame"] thead tr th {{ background-color: {BRAND_LIGHT} !important; }}
</style>
"""


def apply() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


@lru_cache(maxsize=4)
def _encoded(path: str, stamp: float) -> str:
    """Keyed on the file itself, so replacing the logo is picked up without a restart."""
    return "data:image/png;base64," + b64encode(Path(path).read_bytes()).decode("ascii")


def logo_data_uri() -> str:
    """The logo as inline bytes. Empty when the file is missing."""
    if not LOGO.exists():
        return ""
    return _encoded(str(LOGO), LOGO.stat().st_mtime)


def logo(width: int = 170, *, center: bool = False) -> None:
    """The brand logo, embedded in the page rather than served from /media/.

    A media URL has to survive whatever proxy sits in front of the app; inline bytes
    do not. A missing file says so instead of leaving a silent gap.
    """
    source = logo_data_uri()
    if not source:
        st.warning(f"The brand logo could not be found at `{LOGO}`, so the header is "
                   "shown without it.")
        return
    style = f"width:{width}px;max-width:100%;height:auto"
    if center:
        style += ";display:block;margin:0 auto"
    st.markdown(f'<img src="{source}" alt="Fablestay Hotels" style="{style}">',
                unsafe_allow_html=True)


def header(hotel_name: str = "") -> None:
    """Brand block at the very top: logo, report title and the hotel it is for.

    No as-of date here - each tab states its own.
    """
    left, text = st.columns([1, 6])
    with left:
        logo(170)
    with text:
        title = "Daily Operations Report"
        st.markdown(f"#### {title} — {hotel_name}" if hotel_name else f"#### {title}")
        st.caption(f"Fablestay Hotels (demo data) · Template Updated {build_stamp()}")


# Big, high-contrast and moving: a still page reads as broken, a turning one does not.
LOADING_CSS = f"""
<style>
  .dor-loading {{
      position: sticky; top: 0; z-index: 999;
      display: flex; align-items: center; gap: 14px;
      background: {BRAND_PRIMARY}; color: {NEUTRAL_WHITE};
      font-family: {BODY_FONT}; font-size: 1.15rem; font-weight: 600;
      padding: 14px 18px; border-radius: 6px; margin-bottom: 10px;
      box-shadow: 0 2px 6px rgba(0,0,0,0.18);
  }}
  .dor-loading span {{
      width: 22px; height: 22px; flex: none; border-radius: 50%;
      border: 3px solid rgba(255,255,255,0.35);
      border-top-color: {NEUTRAL_WHITE};
      animation: dor-turn 0.9s linear infinite;
  }}
  @keyframes dor-turn {{ to {{ transform: rotate(360deg); }} }}
</style>
"""

# A row of names under a blue underline: the old tab strip, built from a radio so
# that only the chosen section is ever drawn.
TAB_CSS = f"""
<style>
  .st-key-app_section div[role="radiogroup"] {{
      gap: 1.3rem; flex-wrap: wrap; row-gap: 0;
      border-bottom: 2px solid {BRAND_LIGHT}; margin-bottom: 10px;
  }}
  .st-key-app_section div[role="radiogroup"] > label {{
      margin: 0; padding: 7px 2px; white-space: nowrap; cursor: pointer;
      border-bottom: 3px solid transparent;
  }}
  /* The circle is what makes a radio read as a form field rather than a tab. */
  .st-key-app_section div[role="radiogroup"] > label > div:first-child {{
      display: none;
  }}
  .st-key-app_section div[role="radiogroup"] > label p {{
      font-family: {HEADLINE_FONT}; font-size: 0.95rem; color: #5A6678;
      margin: 0 !important;
  }}
  .st-key-app_section div[role="radiogroup"] > label:hover p {{
      color: {BRAND_PRIMARY};
  }}
  .st-key-app_section div[role="radiogroup"] > label:has(input:checked) {{
      border-bottom-color: {BRAND_PRIMARY};
  }}
  .st-key-app_section div[role="radiogroup"] > label:has(input:checked) p {{
      color: {BRAND_PRIMARY}; font-weight: 700;
  }}
</style>
"""

WAIT = "please wait"


def _banner(text: str) -> str:
    return f'{LOADING_CSS}<div class="dor-loading"><span></span>{text}</div>'


def loading_banner() -> str:
    """Shown the moment anything is asked for, before a single file is read."""
    return _banner(f"Loading the report, {WAIT} ...")


def building_banner(hotel_name: str = "") -> str:
    """The second half of the wait: the files are in, the tables are being worked out."""
    who = f" for {hotel_name}" if hotel_name else ""
    return _banner(f"Building the report{who}, {WAIT} ...")
