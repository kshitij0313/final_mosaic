from __future__ import annotations

import ast
import base64
import json
import random
import re
import html
from pathlib import Path
from typing import Any, Dict, List, Tuple

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import yaml

from config import EXPECTED_THEMES_BY_CATEGORY, MOSAIC_PORTFOLIO

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "processed" / "structured_ads.csv"
COMPETITORS_PATH = BASE_DIR / "competitors.yaml"
ASSETS_DIR = BASE_DIR / "assets"
TEAM_BANNER_PATH = ASSETS_DIR / "mosaic_team.png"
INSIGHTS_PATH = BASE_DIR / "data" / "processed" / "insights_summary.json"
FALLBACK_INSIGHTS_PATH = BASE_DIR / "insights_summary.json"
WEEKLY_BRIEF_PATH = BASE_DIR / "data" / "processed" / "weekly_brief.txt"
FALLBACK_WEEKLY_BRIEF_PATH = BASE_DIR / "weekly_brief.txt"

SEGMENT_MAP = {
    "Men": "Men's wellness",
    "Women": "Women's wellness",
    "Children": "Baby care",
}

MOSAIC_PRODUCTS = {
    "Men's wellness": {
        "brand": "Man Matters",
        "products": ["Stage 2 Hair Regrowth Kit", "DHT Blocking Shampoo", "Stage 1 Hair Regrowth Kit", "Hair Care Essentials Kit"],
        "platform": "Instagram",
        "business_role": "Own credible, masculine, problem-solving wellness rather than noisy transformation theatre.",
    },
    "Women's wellness": {
        "brand": "Be Bodywise",
        "products": ["PCOS Balance Capsule", "PCOS Superfood", "PMS Gummies", "PCOS Gummies"],
        "platform": "Instagram",
        "business_role": "Win by making complex hormonal and body concerns feel understandable, trustworthy, and manageable.",
    },
    "Baby care": {
        "brand": "Little Joys",
        "products": ["Multivitamin Gummies 2+ (30 Days Pack)", "2-in-1 Organic Bodywash & Shampoo (200ml)", "Nutrimix Chocolate Nutrition Powder (350g)", "DHA Omega3 Brain Gummies 2+ (30N)"],
        "platform": "Facebook",
        "business_role": "Reduce parental anxiety with calm, practical, evidence-backed reassurance rather than hard-sell baby marketing.",
    },
}

VERIFIED_PRODUCT_BY_BRAND = {
    "Man Matters": "Stage 2 Hair Regrowth Kit",
    "Be Bodywise": "PCOS Balance Capsule",
    "Little Joys": "Multivitamin Gummies 2+ (30 Days Pack)",
}

GLOSSARY_TERMS = {
    "War Score": "A blended score that rewards volume, staying power, format variety, and lower message repetition. Higher means a brand is playing a broader and more durable game.",
    "Opportunity Meter": "A whitespace score based on expected themes that are still under-owned in the current filtered view. Higher means the market still has open territory.",
    "Message Repetition": "How heavily a brand leans on one dominant theme. High repetition can signal either strategic clarity or creative laziness.",
    "Avg. Live Days": "Average number of days visible ads have stayed live. It is not a perfect performance metric, but it is a useful proxy for what teams keep funding.",
    "Tracked Ads": "Visible competitor ads after the active sidebar filters are applied.",
    "Creative Studio": "The deployable layer: what Mosaic should make, why it should work, what to avoid, which metrics to watch, and how to roll it out.",
}

CATEGORY_CREATIVE_SYSTEMS = {
    "Men's wellness": {
        "route_name": "Testimonial + mechanism",
        "asset_type": "UGC video",
        "lead_format": "short-form video",
        "example_open": "You do not lose hair all at once. You lose ground every day you delay treating the cause.",
        "strategic_reason": "The category is usually loud on anxiety and weak on explanation, so Man Matters should combine human tension with a clear mechanism.",
        "visual_direction": "Open with a believable self-shot tension line, cut to mechanism visual, then product routine, then result framing.",
        "structure": [
            "Frame 1: real user tension or frustration in plain language.",
            "Frame 2: show what is actually happening biologically or functionally.",
            "Frame 3: introduce the product as the practical fix, not a miracle promise.",
            "Frame 4: add proof through ingredient, routine logic, or expert support.",
            "Frame 5: close with one clean action and one believable outcome.",
        ],
    },
    "Women's wellness": {
        "route_name": "Authority proof",
        "asset_type": "expert-led video",
        "lead_format": "authority-led video",
        "example_open": "Hair fall, bloating, and irregular cycles are often not separate issues. They usually belong to the same internal pattern.",
        "strategic_reason": "The category often over-indexes on lifestyle tone, so Be Bodywise should win by making complexity feel easier to understand and trust.",
        "visual_direction": "Use a calm clinical palette, symptom graphic, expert-style explanation, product proof frame, then CTA.",
        "structure": [
            "Frame 1: state the connected symptom cluster clearly.",
            "Frame 2: explain why the buyer is seeing these issues together.",
            "Frame 3: position the product as a smarter daily intervention.",
            "Frame 4: show proof, authority, or formulation logic.",
            "Frame 5: close with a calm, confidence-building CTA.",
        ],
    },
    "Baby care": {
        "route_name": "Carousel education",
        "asset_type": "educational carousel",
        "lead_format": "carousel",
        "example_open": "Most baby gut issues are treated like feeding problems. Sometimes the real issue starts in the microbiome.",
        "strategic_reason": "Parents respond well when the brand lowers anxiety through practical understanding, so Little Joys should teach calmly rather than sell aggressively.",
        "visual_direction": "Use a soft, parent-friendly carousel with one idea per card, simple language, clear product role, and reassurance-led progression.",
        "structure": [
            "Card 1: name the parent concern in a calm, specific way.",
            "Card 2: explain the overlooked cause in simple language.",
            "Card 3: show how the product supports the routine.",
            "Card 4: handle one common parent objection or confusion.",
            "Card 5: close with a clean action and trust-building benefit.",
        ],
    },
}

st.set_page_config(
    page_title="Competitor Ad War Room",
    page_icon="⚔️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def parse_theme_list(value) -> List[str]:
    if isinstance(value, list):
        return [str(x) for x in value if str(x).strip()]
    if pd.isna(value):
        return []
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = ast.literal_eval(text)
        if isinstance(parsed, list):
            return [str(x) for x in parsed if str(x).strip()]
    except Exception:
        pass
    return [text]


def mode_or(series: pd.Series, default: str = "unknown") -> str:
    s = series.dropna()
    if s.empty:
        return default
    m = s.mode()
    return str(m.iloc[0]) if not m.empty else default


def pct(part: float, whole: float) -> float:
    return round((part / whole) * 100, 1) if whole else 0.0


@st.cache_data(ttl=3600)
def load_ads() -> pd.DataFrame:
    if not DATA_PATH.exists():
        return pd.DataFrame()

    df = pd.read_csv(DATA_PATH)

    if "start_date" in df.columns:
        df["start_date"] = pd.to_datetime(df["start_date"], errors="coerce")

    numeric_cols = [
        "ad_age_days",
        "theme_count",
        "text_length",
        "image_count",
        "video_count",
        "page_likes",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    df["theme_list"] = df.get("theme_list", "").apply(parse_theme_list)
    df["primary_theme"] = df.get("primary_theme", "other / unclassified").fillna("other / unclassified").astype(str)
    df["format"] = df.get("format", "unknown").fillna("unknown").astype(str).str.lower()
    df["brand"] = df.get("brand", "Unknown").fillna("Unknown").astype(str)
    df["category"] = df.get("category", "Other").fillna("Other").astype(str)
    df["platform"] = df.get("platform", "Unknown").fillna("Unknown").astype(str)
    df["url"] = df.get("url", "").fillna("").astype(str)
    df["ad_text"] = df.get("ad_text", "").fillna("").astype(str)
    df["cta_text"] = df.get("cta_text", "").fillna("").astype(str)
    df["link_caption"] = df.get("link_caption", "").fillna("").astype(str)

    optional_cols = [
        "matched_page_name",
        "page_id",
        "ad_archive_id",
        "raw_display_format",
        "page_verification",
        "competitor_why",
        "brand_query",
    ]
    for col in optional_cols:
        if col not in df.columns:
            df[col] = ""

    return df


@st.cache_data(ttl=3600)
def load_competitors() -> List[dict]:
    if not COMPETITORS_PATH.exists():
        return []
    with COMPETITORS_PATH.open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f) or {}
    return payload.get("brands", [])


@st.cache_data(ttl=3600)
def load_insights() -> Dict[str, Any]:
    candidates = [INSIGHTS_PATH, FALLBACK_INSIGHTS_PATH]
    for path in candidates:
        if path.exists():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
    return {}


@st.cache_data(ttl=3600)
def load_weekly_brief_text() -> str:
    candidates = [WEEKLY_BRIEF_PATH, FALLBACK_WEEKLY_BRIEF_PATH]
    for path in candidates:
        if path.exists():
            try:
                return path.read_text(encoding="utf-8")
            except Exception:
                continue
    return ""


def scoped_insights(insights: Dict[str, Any], categories: List[str]) -> Dict[str, Any]:
    if not insights:
        return {}
    cats = set(categories or [])
    out = dict(insights)
    if cats:
        out["segment_insights"] = [x for x in insights.get("segment_insights", []) if x.get("category") in cats]
        out["creative_briefs"] = [x for x in insights.get("creative_briefs", []) if x.get("segment") in cats]
        gap_records = [x for x in insights.get("gap_records", []) if x.get("category") in cats]
        out["gap_records"] = gap_records
        out["gap_detection"] = [f"{x.get('category')}: nobody is really owning '{x.get('theme')}'." for x in gap_records]
    return out


def get_segment_insight(insights: Dict[str, Any], category: str) -> Dict[str, Any]:
    for item in insights.get("segment_insights", []):
        if item.get("category") == category:
            return item
    return {}


def get_segment_brief(insights: Dict[str, Any], category: str) -> Dict[str, Any]:
    for item in insights.get("creative_briefs", []):
        if item.get("segment") == category:
            return item
    return {}


def title_case_words(text: str) -> str:
    return str(text).replace("_", " ").replace("/", " / ").title()


def verified_product_name(brand: str, fallback: str = "") -> str:
    return VERIFIED_PRODUCT_BY_BRAND.get(str(brand).strip(), fallback or "Focus product")


def extract_campaign_pressure(text: str) -> float:
    text = str(text or "")
    m = re.search(r"(\d+(?:\.\d+)?)%", text)
    return float(m.group(1)) if m else 0.0


def campaign_priority_tier(rank: int) -> str:
    return {1: "P1", 2: "P1", 3: "P2"}.get(int(rank or 0), "P3")


def rough_number(value: float) -> str:
    try:
        num = float(value)
    except Exception:
        return str(value)
    if num >= 950:
        return "1,000+"
    if num >= 100:
        return f"{int(round(num, -1)):,}"
    return str(int(round(num)))


def polish_strategy_text(text: str) -> str:
    text = str(text or "").strip()
    if not text:
        return ""
    text = re.sub(r"(\d+\.\d+)%", lambda m: f"~{round(float(m.group(1)))}%", text)
    text = re.sub(r"War Score (\d+\.\d+)", lambda m: f"War Score {round(float(m.group(1)))}", text)

    def _replace_days(match: re.Match) -> str:
        value = float(match.group("num"))
        return f"{match.group('prefix')}{rough_number(value)}{match.group('suffix')}"

    text = re.sub(
        r"(?P<prefix>\b(?:about|around|roughly|approximately|averaging about|averaging roughly|is averaging about|is averaging roughly|at roughly|currently has the oldest average live ads at)\s+)(?P<num>\d+(?:\.\d+)?)(?P<suffix>\s+(?:live\s+)?days)",
        _replace_days,
        text,
        flags=re.I,
    )
    text = re.sub(r"(?P<prefix>\b)(?P<num>\d{4,})(?P<suffix>\s+(?:live\s+)?days)", _replace_days, text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def html_text_block(text: str) -> str:
    clean = polish_strategy_text(text)
    if not clean:
        return '<div class="studio-card-empty">No additional note available.</div>'
    parts = [p.strip() for p in clean.split("\n") if p.strip()]
    return ''.join(f'<p>{html.escape(part)}</p>' for part in parts)


def html_bullet_list(items: List[str], empty_text: str = "No additional notes available.") -> str:
    cleaned = [polish_strategy_text(x) for x in (items or []) if str(x).strip()]
    if not cleaned:
        return f'<div class="studio-card-empty">{html.escape(empty_text)}</div>'
    bullets = ''.join(f'<li>{html.escape(item)}</li>' for item in cleaned)
    return f'<ul class="studio-list">{bullets}</ul>'


def render_text_card(title: str, body_html: str, tone: str = "", compact: bool = False) -> None:
    tone_class = f" studio-text-card--{tone}" if tone else ""
    compact_class = " studio-text-card--compact" if compact else ""
    st.markdown(
        f'<div class="studio-text-card{tone_class}{compact_class}"><div class="studio-card-title">{title}</div><div class="studio-card-body">{body_html}</div></div>',
        unsafe_allow_html=True,
    )


def image_to_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    ext = path.suffix.lower().lstrip(".") or "png"
    data = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:image/{ext};base64,{data}"


def apply_custom_css():
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at top left, rgba(74,57,175,0.18), transparent 26%),
                radial-gradient(circle at top right, rgba(0,160,220,0.10), transparent 20%),
                #05101c;
        }
        .block-container {
            max-width: 1480px;
            padding-top: 0.35rem;
            padding-bottom: 2.2rem;
        }
        .mosaic-banner {
            background: linear-gradient(135deg, rgba(9,18,33,.98), rgba(14,31,55,.96));
            border: 1px solid rgba(168, 194, 255, .14);
            border-radius: 26px;
            overflow: hidden;
            box-shadow: 0 16px 48px rgba(0,0,0,.18);
            margin-bottom: 16px;
        }
        .mosaic-banner-grid {
            display: grid;
            grid-template-columns: 1.15fr .85fr;
            align-items: stretch;
            gap: 0;
        }
        .mosaic-copy {
            padding: 26px 28px 24px 28px;
        }
        .mosaic-kicker {
            font-size: .82rem;
            text-transform: uppercase;
            letter-spacing: .12em;
            color: #9fd8ff;
            font-weight: 700;
        }
        .mosaic-headline {
            font-size: 2.15rem;
            line-height: 1.04;
            font-weight: 820;
            margin-top: 10px;
            max-width: 760px;
            color: #f6f7ff;
        }
        .mosaic-sub {
            font-size: 1rem;
            color: #c5d1ee;
            max-width: 720px;
            margin-top: 10px;
            line-height: 1.55;
        }
        .mosaic-pill-row {
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
            margin-top: 16px;
        }
        .mosaic-pill {
            padding: 8px 12px;
            border-radius: 999px;
            background: rgba(136, 163, 255, .10);
            border: 1px solid rgba(136, 163, 255, .18);
            color: #e7ebff;
            font-size: .83rem;
            font-weight: 600;
        }
        .mosaic-image {
            min-height: 100%;
            background-size: cover;
            background-position: center;
            position: relative;
        }
        .mosaic-image::after {
            content: '';
            position: absolute;
            inset: 0;
            background: linear-gradient(90deg, rgba(9,18,33,0.05), rgba(9,18,33,0.18));
        }
        .hero {
            background: linear-gradient(135deg, rgba(77,55,188,0.82), rgba(4,67,102,0.88));
            border: 1px solid rgba(182, 179, 255, 0.18);
            border-radius: 28px;
            padding: 28px 30px 24px 30px;
            margin-bottom: 16px;
            box-shadow: 0 18px 60px rgba(0,0,0,0.22);
        }
        .eyebrow {
            font-size: 0.85rem;
            color: #c2c9ff;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: 0.11em;
        }
        .hero-title {
            font-size: 2.9rem;
            font-weight: 850;
            line-height: 1.04;
            margin-top: 8px;
            margin-bottom: 8px;
            color: #f7f8ff;
        }
        .chip-row {
            display: flex;
            gap: 12px;
            flex-wrap: wrap;
            margin-top: 18px;
        }
        .chip {
            background: rgba(169, 178, 255, 0.10);
            border: 1px solid rgba(169, 178, 255, 0.18);
            padding: 10px 14px;
            border-radius: 999px;
            font-size: 0.92rem;
            font-weight: 700;
            color: #eef1ff;
        }
        .card {
            background: linear-gradient(180deg, rgba(12,19,34,0.98), rgba(10,16,28,0.98));
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 22px;
            padding: 18px 18px 14px 18px;
            box-shadow: 0 12px 40px rgba(0,0,0,0.14);
            height: 100%;
        }
        .metric-label {
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #a8b4ff;
            font-weight: 800;
        }
        .metric-value {
            font-size: 2.2rem;
            font-weight: 850;
            line-height: 1;
            margin-top: 14px;
            color: #f7f8ff;
        }
        .metric-note {
            font-size: 0.96rem;
            color: #a8b6da;
            margin-top: 10px;
            line-height: 1.5;
        }
        .battle-card {
            padding: 16px 18px;
            border-radius: 20px;
            border: 1px solid rgba(255,255,255,0.08);
            background: rgba(13,22,37,0.95);
            margin-bottom: 12px;
        }
        .battle-kicker {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 999px;
            background: rgba(120,102,255,0.14);
            color: #d9d0ff;
            font-size: 0.76rem;
            font-weight: 800;
            margin-bottom: 8px;
        }
        .battle-title {
            font-size: 1.05rem;
            font-weight: 800;
            margin-bottom: 6px;
            color: #f6f7ff;
        }
        .battle-copy {
            color: #c9d2eb;
            font-size: 0.98rem;
            line-height: 1.58;
        }
        .know-box {
            border-radius: 18px;
            border: 1px solid rgba(255,255,255,.08);
            background: rgba(10,17,29,.95);
            padding: 14px 16px;
        }
        .know-kicker {
            font-size: .78rem;
            letter-spacing: .08em;
            text-transform: uppercase;
            color: #8ec9ff;
            font-weight: 700;
            margin-bottom: 8px;
        }
        .glossary-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0,1fr));
            gap: 10px;
            margin-top: 6px;
        }
        .glossary-item {
            padding: 12px 14px;
            border-radius: 16px;
            background: rgba(12,18,30,.92);
            border: 1px solid rgba(255,255,255,.08);
        }
        .glossary-term {
            font-size: .92rem;
            font-weight: 800;
            margin-bottom: 6px;
            color: #f6f7ff;
        }
        .glossary-def {
            font-size: .9rem;
            color: #c2cbe3;
            line-height: 1.5;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 10px;
        }
        .stTabs [data-baseweb="tab"] {
            height: 48px;
            border-radius: 999px;
            padding-left: 18px;
            padding-right: 18px;
            background: rgba(255,255,255,0.03);
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, rgba(100,89,255,0.25), rgba(67,191,255,0.18));
        }
        details {
            border-radius: 18px;
            overflow: hidden;
        }
        details summary {
            padding-top: 2px;
            padding-bottom: 2px;
        }
        .section-gap {
            height: 36px;
        }
        .studio-intro {
            background: linear-gradient(135deg, rgba(13,24,42,.96), rgba(9,19,33,.96));
            border: 1px solid rgba(255,255,255,.08);
            border-radius: 24px;
            padding: 18px 20px 16px 20px;
            margin-bottom: 14px;
        }
        .studio-kicker {
            font-size: .78rem;
            text-transform: uppercase;
            letter-spacing: .1em;
            color: #8fd1ff;
            font-weight: 800;
            margin-bottom: 8px;
        }
        .studio-title {
            font-size: 1.38rem;
            line-height: 1.2;
            color: #f7f8ff;
            font-weight: 820;
            margin-bottom: 8px;
        }
        .studio-subtitle {
            font-size: .98rem;
            line-height: 1.58;
            color: #c8d2ea;
        }
        .studio-brief-shell {
            background: linear-gradient(180deg, rgba(9,18,33,.98), rgba(9,17,29,.98));
            border: 1px solid rgba(255,255,255,.08);
            border-radius: 26px;
            padding: 18px;
            box-shadow: 0 12px 40px rgba(0,0,0,.14);
            margin-bottom: 16px;
        }
        .studio-header-kicker {
            font-size: .78rem;
            color: #9aa8cf;
            font-weight: 700;
            margin-bottom: 10px;
        }
        .studio-meta-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 10px;
            margin-top: 14px;
            margin-bottom: 12px;
        }
        .studio-meta-card {
            background: rgba(255,255,255,.03);
            border: 1px solid rgba(255,255,255,.08);
            border-radius: 18px;
            padding: 12px 14px;
            min-height: 94px;
        }
        .studio-meta-label {
            font-size: .75rem;
            text-transform: uppercase;
            letter-spacing: .08em;
            color: #9bb0dd;
            font-weight: 800;
            margin-bottom: 8px;
        }
        .studio-meta-value {
            font-size: 1.05rem;
            line-height: 1.25;
            font-weight: 780;
            color: #f6f7ff;
            white-space: normal;
            word-break: break-word;
            overflow-wrap: anywhere;
        }
        .studio-badge-row {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
            margin-top: 10px;
            margin-bottom: 4px;
        }
        .studio-badge {
            display: inline-block;
            padding: 6px 10px;
            border-radius: 999px;
            background: rgba(129,164,255,.10);
            border: 1px solid rgba(129,164,255,.18);
            color: #dde5ff;
            font-size: .78rem;
            font-weight: 700;
        }
        .action-example {
            margin-top: 12px;
            padding-top: 12px;
            border-top: 1px solid rgba(255,255,255,.08);
            color: #9fd8ff;
            font-size: .92rem;
            line-height: 1.55;
        }
        .cheat-sheet-block {
            margin-top: 18px;
            margin-bottom: 10px;
        }
        .studio-signal-strip {
            display: flex;
            gap: 10px;
            flex-wrap: wrap;
            margin-top: 14px;
        }
        .studio-signal-chip {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            padding: 8px 12px;
            border-radius: 999px;
            background: rgba(255,255,255,.04);
            border: 1px solid rgba(255,255,255,.08);
            color: #e8ecff;
            font-size: .84rem;
            font-weight: 700;
        }
        .studio-section-label {
            font-size: .76rem;
            text-transform: uppercase;
            letter-spacing: .1em;
            color: #8ed3ff;
            font-weight: 800;
            margin-bottom: 8px;
        }
        .studio-mini-note {
            margin-top: 10px;
            color: #aebada;
            font-size: .9rem;
            line-height: 1.55;
        }
        .studio-map-grid {
            display: grid;
            grid-template-columns: 1fr;
            gap: 10px;
        }
        .studio-map-card {
            padding: 12px 14px;
            border-radius: 16px;
            background: rgba(255,255,255,.03);
            border: 1px solid rgba(255,255,255,.08);
        }
        .studio-map-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            margin-bottom: 8px;
        }
        .studio-map-theme {
            font-size: .98rem;
            font-weight: 780;
            color: #f7f8ff;
        }
        .studio-map-pill {
            display: inline-block;
            padding: 4px 9px;
            border-radius: 999px;
            font-size: .74rem;
            font-weight: 800;
            letter-spacing: .04em;
            text-transform: uppercase;
        }
        .studio-map-pill-high {
            background: rgba(255,120,120,.14);
            border: 1px solid rgba(255,120,120,.22);
            color: #ffc8c8;
        }
        .studio-map-pill-medium {
            background: rgba(255,197,102,.14);
            border: 1px solid rgba(255,197,102,.22);
            color: #ffe0ad;
        }
        .studio-map-pill-low {
            background: rgba(129,226,167,.14);
            border: 1px solid rgba(129,226,167,.22);
            color: #cfffe0;
        }
        .studio-next-move {
            margin-top: 14px;
            padding: 14px 16px;
            border-radius: 18px;
            background: linear-gradient(135deg, rgba(86,102,255,.12), rgba(43,182,255,.10));
            border: 1px solid rgba(139,169,255,.18);
        }
        .studio-next-move-title {
            font-size: .8rem;
            text-transform: uppercase;
            letter-spacing: .1em;
            color: #a8ceff;
            font-weight: 800;
            margin-bottom: 8px;
        }
        .studio-brief-shell h3 {
            margin-bottom: 0.35rem;
        }

        .studio-text-card {
            background: rgba(255,255,255,.03);
            border: 1px solid rgba(255,255,255,.08);
            border-radius: 20px;
            padding: 20px 22px;
            min-height: 236px;
            height: 100%;
            margin-bottom: 14px;
            box-shadow: inset 0 1px 0 rgba(255,255,255,.02);
        }
        .studio-text-card--compact { min-height: 208px; }
        .studio-text-card--accent { background: linear-gradient(180deg, rgba(22,38,68,.72), rgba(12,23,41,.88)); }
        .studio-text-card--map { background: linear-gradient(180deg, rgba(20,28,47,.88), rgba(10,18,30,.96)); }
        .studio-card-title {
            font-size: 1.08rem;
            line-height: 1.2;
            color: #f6f8ff;
            font-weight: 820;
            margin-bottom: 12px;
        }
        .studio-card-body { color: #d3dcf2; font-size: .98rem; line-height: 1.72; }
        .studio-card-body p { margin: 0 0 10px 0; }
        .studio-card-body p:last-child { margin-bottom: 0; }
        .studio-card-body strong { color: #f7f8ff; }
        .studio-card-empty { color: #9eaacc; }
        .studio-list { margin: 0; padding-left: 1.15rem; }
        .studio-list li { margin: 0 0 8px 0; }
        .studio-callout-line {
            margin-top: 12px;
            padding-top: 12px;
            border-top: 1px solid rgba(255,255,255,.08);
        }
        .studio-deploy-stack { display: grid; gap: 10px; }
        .studio-deploy-chip {
            padding: 11px 13px;
            border-radius: 14px;
            background: rgba(255,255,255,.035);
            border: 1px solid rgba(255,255,255,.08);
            color: #e8eeff;
            font-size: .94rem;
            line-height: 1.55;
        }
        .studio-deploy-chip strong { color: #ffffff; }

        .studio-meta-card {
            min-height: 88px;
        }
        .studio-meta-value {
            font-size: .98rem;
            line-height: 1.35;
            font-weight: 760;
            color: #f6f7ff;
            white-space: normal;
            word-break: normal;
            overflow-wrap: anywhere;
        }
        @media (max-width: 1180px) {
            .studio-meta-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        @media (max-width: 980px) {
            .mosaic-banner-grid { grid-template-columns: 1fr; }
            .mosaic-image { min-height: 260px; }
            .glossary-grid { grid-template-columns: 1fr; }
            .studio-meta-grid { grid-template-columns: 1fr; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, note: str):
    st.markdown(
        f"""
        <div class="card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_battle_card(title: str, copy: str, kicker: str = "Signal", footer: str = ""):
    footer_html = f'<div class="action-example">{footer}</div>' if footer else ""
    st.markdown(
        f"""
        <div class="battle-card">
            <div class="battle-kicker">{kicker}</div>
            <div class="battle-title">{title}</div>
            <div class="battle-copy">{copy}</div>
            {footer_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def trigger_brand_rain():
    tokens = ["Man Matters", "Be Bodywise", "Little Joys", "Root Labs"] * 5
    random.shuffle(tokens)

    token_html = []
    for token in tokens:
        left = random.randint(2, 95)
        duration = round(random.uniform(3.2, 5.8), 2)
        delay = round(random.uniform(0.0, 1.4), 2)
        size = random.choice(["0.78rem", "0.82rem", "0.9rem"])
        token_html.append(
            f"""
            <div class="mosaic-rain-token"
                 style="left:{left}vw; animation-duration:{duration}s; animation-delay:{delay}s; font-size:{size};">
                {token}
            </div>
            """
        )

    html = f"""
    <script>
    const oldWrap = window.parent.document.getElementById("mosaic-brand-rain");
    if (oldWrap) oldWrap.remove();
    const oldStyle = window.parent.document.getElementById("mosaic-brand-rain-style");
    if (oldStyle) oldStyle.remove();

    const style = window.parent.document.createElement("style");
    style.id = "mosaic-brand-rain-style";
    style.innerHTML = `
        #mosaic-brand-rain {{
            position: fixed;
            inset: 0;
            overflow: hidden;
            pointer-events: none;
            z-index: 999999;
        }}
        #mosaic-brand-rain .mosaic-rain-token {{
            position: fixed;
            top: -60px;
            color: rgba(255,255,255,.92);
            background: linear-gradient(135deg, rgba(109,92,255,.30), rgba(44,182,255,.22));
            border: 1px solid rgba(255,255,255,.18);
            border-radius: 999px;
            padding: 7px 12px;
            font-weight: 800;
            letter-spacing: .01em;
            backdrop-filter: blur(10px);
            box-shadow: 0 8px 24px rgba(0,0,0,.18);
            animation-name: mosaicBrandRain;
            animation-timing-function: linear;
            animation-iteration-count: 1;
            white-space: nowrap;
        }}
        @keyframes mosaicBrandRain {{
            0% {{ transform: translateY(-40px) rotate(0deg); opacity: 0; }}
            10% {{ opacity: 1; }}
            100% {{ transform: translateY(120vh) rotate(10deg); opacity: 0; }}
        }}
    `;
    window.parent.document.head.appendChild(style);

    const wrap = window.parent.document.createElement("div");
    wrap.id = "mosaic-brand-rain";
    wrap.innerHTML = `{''.join(token_html)}`;
    window.parent.document.body.appendChild(wrap);

    setTimeout(() => {{
        const node = window.parent.document.getElementById("mosaic-brand-rain");
        if (node) node.remove();
        const styleNode = window.parent.document.getElementById("mosaic-brand-rain-style");
        if (styleNode) styleNode.remove();
    }}, 5200);
    </script>
    """
    components.html(html, height=0, width=0)


def explode_themes(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=list(df.columns) + ["theme"])
    out = df.copy()
    out["theme_list"] = out["theme_list"].apply(lambda x: x if x else ["other / unclassified"])
    return out.explode("theme_list").rename(columns={"theme_list": "theme"})


def compute_brand_scores(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(
            columns=["brand", "activity", "diversity", "survival", "theme_diversity", "repetition", "opportunity", "war_score"]
        )

    ex = explode_themes(df)
    g = df.groupby("brand")
    activity = g.size().rename("activity")
    diversity = g["format"].nunique().rename("diversity")
    survival = g["ad_age_days"].mean().rename("survival")
    theme_diversity = ex.groupby("brand")["theme"].nunique().rename("theme_diversity")
    dominant_share = ex.groupby(["brand", "theme"]).size().groupby(level=0).max() / ex.groupby("brand").size()
    repetition = (dominant_share * 100).rename("repetition")

    score_df = pd.concat([activity, diversity, survival, theme_diversity, repetition], axis=1).fillna(0).reset_index()

    def norm(series: pd.Series) -> pd.Series:
        if series.max() == series.min():
            return pd.Series([50.0] * len(series), index=series.index)
        return (series - series.min()) / (series.max() - series.min()) * 100

    score_df["opportunity"] = (100 - score_df["repetition"]).clip(lower=0)
    score_df["war_score"] = (
        0.30 * norm(score_df["activity"])
        + 0.25 * norm(score_df["survival"])
        + 0.20 * norm(score_df["diversity"])
        + 0.15 * norm(score_df["theme_diversity"])
        + 0.10 * score_df["opportunity"]
    ).round(1)

    return score_df.sort_values("war_score", ascending=False)


def opportunity_meter(df: pd.DataFrame) -> Tuple[float, List[str]]:
    ex = explode_themes(df)
    misses: List[str] = []
    total = 0
    missing = 0
    visible_categories = set(df["category"].dropna().unique())

    for category, expected_themes in EXPECTED_THEMES_BY_CATEGORY.items():
        if category not in visible_categories:
            continue
        cat_themes = set(ex[ex["category"] == category]["theme"].astype(str).str.lower())
        for theme in expected_themes:
            total += 1
            if theme.lower() not in cat_themes:
                missing += 1
                misses.append(f"{category}: nobody is properly owning '{theme}' yet.")

    return round((missing / total) * 100, 1) if total else 0.0, misses[:10]


def compute_top_ads(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    def score_row(row: pd.Series) -> float:
        age = min(float(row.get("ad_age_days", 0) or 0), 120)
        fmt = str(row.get("format", "unknown")).lower()
        theme_count = float(row.get("theme_count", 0) or 0)
        text_len = float(row.get("text_length", 0) or 0)

        score = (age / 120) * 45
        score += {"video": 20, "carousel": 14, "static image": 10}.get(fmt, 6)
        score += min(theme_count * 3, 12)
        score += 8 if 40 <= text_len <= 260 else (4 if text_len > 0 else 0)

        text = str(row.get("ad_text", "")).lower()
        if any(k in text for k in ["doctor", "science-backed", "dermatologist", "gynaecologist", "gynecologist"]):
            score += 4
        if any(k in text for k in ["review", "before and after", "worked for me", "real results", "testimonial"]):
            score += 4

        return round(min(score, 100), 1)

    out = df.copy()
    out["performance_proxy_score"] = out.apply(score_row, axis=1)
    return out.sort_values(["performance_proxy_score", "ad_age_days"], ascending=[False, False])


def build_theme_chart(df: pd.DataFrame):
    ex = explode_themes(df)
    chart_df = (
        ex[ex["theme"].ne("other / unclassified")]
        .groupby("theme")
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
        .head(10)
    )
    if chart_df.empty:
        return None

    return (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6)
        .encode(
            x=alt.X("count:Q", title="Mentions"),
            y=alt.Y("theme:N", sort="-x", title=None),
            tooltip=["theme", "count"],
        )
        .properties(height=330)
    )


def build_format_chart(df: pd.DataFrame):
    chart_df = (
        df[df["format"].ne("unknown")]
        .groupby(["category", "format"])
        .size()
        .reset_index(name="count")
    )
    if chart_df.empty:
        return None

    return (
        alt.Chart(chart_df)
        .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
        .encode(
            x=alt.X("category:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=180)),
            xOffset=alt.XOffset("format:N"),
            y=alt.Y("count:Q", title="Ads"),
            color=alt.Color("format:N", title="Format"),
            tooltip=["category", "format", "count"],
        )
        .properties(height=330)
    )


def render_mosaic_banner():
    image_uri = image_to_data_uri(TEAM_BANNER_PATH)
    image_style = (
        f"background-image:url('{image_uri}');"
        if image_uri
        else "background: linear-gradient(135deg, rgba(62,76,143,.5), rgba(17,77,109,.5));"
    )

    brand_pills = "".join([f'<div class="mosaic-pill">{brand}</div>' for brand in MOSAIC_PORTFOLIO.keys()])

    st.markdown(
        f"""
        <div class="mosaic-banner">
            <div class="mosaic-banner-grid">
                <div class="mosaic-copy">
                    <div class="mosaic-kicker">Mosaic Wellness portfolio</div>
                    <div class="mosaic-headline">
                        One command center for Man Matters, Be Bodywise, Little Joys, and Root Labs.
                    </div>
                    <div class="mosaic-sub">
                        Track who is scaling, who is repeating themselves, and where Mosaic can move with a sharper angle.
                    </div>
                    <div class="mosaic-pill-row">{brand_pills}</div>
                </div>
                <div class="mosaic-image" style="{image_style}"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_fun_facts(df: pd.DataFrame, score_df: pd.DataFrame, competitors: List[dict]) -> List[str]:
    facts: List[str] = []
    visible_brands = set(df["brand"].dropna().unique())

    for item in competitors:
        brand = item.get("brand", "")
        why = item.get("why", "")
        if brand and brand in visible_brands and why:
            facts.append(f"{brand} is in the watchlist because {why}")

    if not score_df.empty:
        leader = score_df.iloc[0]
        facts.append(f"{leader['brand']} currently leads the War Score at {leader['war_score']}")
        repeater = score_df.sort_values("repetition", ascending=False).iloc[0]
        facts.append(f"{repeater['brand']} is leaning hardest on one message cluster at {repeater['repetition']:.1f}% repetition")

    if not df.empty:
        oldest = df.groupby("brand")["ad_age_days"].mean().sort_values(ascending=False)
        if not oldest.empty:
            facts.append(f"{oldest.index[0]} has the oldest average live ads in the current view at {oldest.iloc[0]:.1f} days")
        ex = explode_themes(df)
        theme_ex = ex[ex["theme"] != "other / unclassified"]
        if not theme_ex.empty:
            top_theme = theme_ex["theme"].value_counts().idxmax()
            facts.append(f"'{top_theme}' is the most repeated theme in the current filtered battlefield")

    if not facts:
        facts.append("Refresh after loading competitor data and this box will start dropping useful facts.")

    return facts


def render_rotating_fact(df: pd.DataFrame, score_df: pd.DataFrame, competitors: List[dict]):
    facts = build_fun_facts(df, score_df, competitors)
    idx = st.session_state.get("fact_idx", 0) % len(facts)
    fun_fact = facts[idx]

    with st.expander("📘 Know your competitors", expanded=False):
        st.markdown(
            f"""
            <div class="know-box">
                <div class="know-kicker">Fresh fact</div>
                <div style="font-size:1.05rem; font-weight:800; margin-bottom:8px; color:#f6f7ff;">
                    One useful thing to know right now
                </div>
                <div style="color:#dce4ff; line-height:1.58;">
                    {fun_fact}.
                </div>
                <div style="margin-top:10px; color:#9fb1dd; font-size:.9rem;">
                    Use “Drop the Mosaic confetti” in the sidebar and this box rotates to a new competitor fact on rerun.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_glossary():
    items = "".join(
        [
            f"""
            <div class="glossary-item">
                <div class="glossary-term">{term}</div>
                <div class="glossary-def">{desc}</div>
            </div>
            """
            for term, desc in GLOSSARY_TERMS.items()
        ]
    )

    with st.expander("📚 Glossary", expanded=False):
        st.markdown(
            f"""
            <div class="glossary-grid">
                {items}
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_competitor_cheat_sheet(df: pd.DataFrame, score_df: pd.DataFrame, competitors: List[dict]):
    st.markdown('<div class="cheat-sheet-block"></div>', unsafe_allow_html=True)
    render_rotating_fact(df, score_df, competitors)
    render_glossary()


def filter_ads(df: pd.DataFrame) -> pd.DataFrame:
    st.sidebar.markdown("## Filters")

    segment_options = list(SEGMENT_MAP.keys())
    selected_segments = st.sidebar.multiselect(
        "Wellness Segment",
        segment_options,
        default=segment_options,
    )
    selected_categories = [SEGMENT_MAP[s] for s in selected_segments]

    date_vals = df["start_date"].dropna()
    date_range = None
    if not date_vals.empty:
        min_d, max_d = date_vals.min().date(), date_vals.max().date()
        date_range = st.sidebar.date_input(
            "Date Range",
            value=(min_d, max_d),
            min_value=min_d,
            max_value=max_d,
        )

    if st.sidebar.button("🔄 Refresh Data"):
        st.cache_data.clear()
        st.rerun()

    if st.sidebar.button("Drop the Mosaic confetti"):
        st.session_state["trigger_brand_rain"] = True
        st.session_state["fact_idx"] = st.session_state.get("fact_idx", 0) + 1
        st.rerun()

    out = df.copy()
    if selected_categories:
        out = out[out["category"].isin(selected_categories)]

    if date_range and isinstance(date_range, tuple) and len(date_range) == 2:
        start, end = date_range
        out = out[(out["start_date"].dt.date >= start) & (out["start_date"].dt.date <= end)]

    return out


def category_snapshot(df: pd.DataFrame, category: str, score_df: pd.DataFrame) -> Dict:
    cat_df = df[df["category"] == category].copy()
    cat_ex = explode_themes(cat_df)

    if cat_df.empty:
        return {}

    mosaic_meta = MOSAIC_PRODUCTS.get(
        category,
        {"brand": "Mosaic", "products": ["Core Product"], "platform": "Instagram", "business_role": ""},
    )
    mosaic_brand = mosaic_meta["brand"]
    product = mosaic_meta["products"][0]

    cat_brands = cat_df["brand"].dropna().unique().tolist()
    cat_scores = score_df[score_df["brand"].isin(cat_brands)].sort_values("war_score", ascending=False)
    leader_brand = cat_scores.iloc[0]["brand"] if not cat_scores.empty else mode_or(cat_df["brand"], "Unknown")
    leader_score = float(cat_scores.iloc[0]["war_score"]) if not cat_scores.empty else 0.0

    theme_counts = cat_ex[cat_ex["theme"] != "other / unclassified"]["theme"].value_counts()
    crowded_theme = theme_counts.index[0] if not theme_counts.empty else "discount / offer"
    crowded_share = pct(theme_counts.iloc[0], len(cat_ex)) if not theme_counts.empty else 0.0
    second_theme = theme_counts.index[1] if len(theme_counts) > 1 else "doctor authority"

    expected = EXPECTED_THEMES_BY_CATEGORY.get(category, [])
    present = set(cat_ex["theme"].astype(str).str.lower())
    whitespace = next((t for t in expected if t not in present), "doctor authority")

    best_format_series = cat_df[cat_df["format"] != "unknown"].groupby("format")["ad_age_days"].mean()
    best_format = best_format_series.idxmax() if not best_format_series.empty else "video"
    best_days = round(float(best_format_series.max()), 1) if not best_format_series.empty else 0.0

    dominant_platform = mode_or(cat_df["platform"], mosaic_meta["platform"])
    avg_days = round(float(cat_df["ad_age_days"].mean()), 1)

    recent_ads = 0
    newest_window = cat_df.dropna(subset=["start_date"]).copy()
    if not newest_window.empty:
        latest = newest_window["start_date"].max()
        recent_ads = int((newest_window["start_date"] >= latest - pd.Timedelta(days=14)).sum())

    classified_rate = round((cat_df["primary_theme"].ne("other / unclassified").sum() / len(cat_df)) * 100, 1) if len(cat_df) else 0.0
    repetition_pressure = round(theme_counts.iloc[0] / theme_counts.sum() * 100, 1) if not theme_counts.empty else 0.0
    category_noise = "high" if repetition_pressure >= 30 else ("medium" if repetition_pressure >= 18 else "low")

    return {
        "category": category,
        "mosaic_brand": mosaic_brand,
        "product": product,
        "leader_brand": leader_brand,
        "leader_score": round(leader_score, 1),
        "crowded_theme": crowded_theme,
        "second_theme": second_theme,
        "crowded_share": crowded_share,
        "whitespace": whitespace,
        "best_format": best_format,
        "best_days": best_days,
        "avg_days": avg_days,
        "recent_ads": recent_ads,
        "classified_rate": classified_rate,
        "launch_platform": dominant_platform if dominant_platform != "Unknown" else mosaic_meta["platform"],
        "ad_count": len(cat_df),
        "category_noise": category_noise,
        "business_role": mosaic_meta["business_role"],
    }


def build_consultant_summary(filtered: pd.DataFrame, score_df: pd.DataFrame, insights: Dict[str, Any] | None = None) -> str:
    if filtered.empty:
        return "No ads match the current filters."

    if insights and insights.get("overview", {}).get("executive_read"):
        return insights["overview"]["executive_read"]

    ex = explode_themes(filtered)
    theme_ex = ex[ex["theme"] != "other / unclassified"]
    top_theme = theme_ex["theme"].value_counts().index[0] if not theme_ex.empty else "unclassified messaging"
    top_fmt = mode_or(filtered[filtered["format"] != "unknown"]["format"], "creative")
    leader_brand = score_df.iloc[0]["brand"] if not score_df.empty else mode_or(filtered["brand"], "a competitor")
    opp_score, _ = opportunity_meter(filtered)

    return (
        f"The market is active, but the stronger signal is that it is getting easier to predict. "
        f"{top_fmt.title()} is carrying most of the visible load, '{top_theme}' is becoming a repeatable category script, "
        f"and {leader_brand} is currently converting consistency into control. "
        f"Mosaic's opportunity is to use sharper positioning, stronger proof, and faster ownership of under-developed message space. "
        f"The current Opportunity Meter sits at {opp_score}."
    )


def build_overview_decode_cards(filtered: pd.DataFrame, score_df: pd.DataFrame, insights: Dict[str, Any] | None = None) -> List[Dict]:
    cards = []
    categories = filtered["category"].dropna().unique().tolist()

    if insights and insights.get("segment_insights"):
        for category in categories:
            seg = get_segment_insight(insights, category)
            if not seg:
                continue
            cards.append(
                {
                    "kicker": category,
                    "title": f"{seg.get('brand', 'Mosaic')}: category diagnosis",
                    "copy": seg.get("category_pattern") or seg.get("market_read") or "",
                    "subcopy": seg.get("strategic_implication") or seg.get("opportunity") or "",
                    "tag": f"Open lane: {title_case_words(seg.get('gap_theme', 'Opportunity'))}",
                }
            )
        if cards:
            return cards[:3]

    for category in categories:
        snap = category_snapshot(filtered, category, score_df)
        if not snap:
            continue
        cards.append(
            {
                "kicker": category,
                "title": f"{snap['mosaic_brand']}: category pattern",
                "copy": (
                    f"{snap['leader_brand']} is setting the pace, but the more important pattern is that '{snap['crowded_theme']}' is now becoming the market default. "
                    f"That makes '{snap['whitespace']}' more valuable because it is still less occupied and easier for Mosaic to own."
                ),
                "subcopy": "",
                "tag": f"Open lane: {title_case_words(snap['whitespace'])}",
            }
        )
    return cards[:3]


def build_action_examples(insights: Dict[str, Any] | None = None) -> Dict[str, str]:
    examples: Dict[str, str] = {}
    if insights and insights.get("creative_briefs"):
        for brief in insights.get("creative_briefs", []):
            brand = str(brief.get("brand", "")).strip()
            opening = str(brief.get("opening_line", "")).strip()
            route = str(brief.get("route_name", "")).strip()
            if brand and opening:
                examples[brand] = f"<strong>Example test:</strong> Open with ‘{opening}’ and keep the rest of the body stable so the team is only testing the opening lens. Use this as the first controlled weekly campaign idea for the route."
            elif brand and route:
                examples[brand] = f"<strong>Example test:</strong> Build one first-pass asset around the {route.lower()} route and compare it against the current category default."
    return examples


def infer_action_category(title: str, copy: str) -> str | None:
    combined = f"{title} {copy}".lower()
    for category, meta in MOSAIC_PRODUCTS.items():
        if meta["brand"].lower() in combined:
            return category
    return None


def enrich_action_items(actions: List[Dict[str, str]], insights: Dict[str, Any] | None = None) -> List[Dict[str, str]]:
    examples = build_action_examples(insights)
    enriched: List[Dict[str, str]] = []
    for item in actions:
        brand = next((meta["brand"] for meta in MOSAIC_PRODUCTS.values() if meta["brand"] in str(item.get("title", ""))), "")
        example = examples.get(brand, "")
        if not example:
            category = infer_action_category(item.get("title", ""), item.get("copy", ""))
            if category:
                system = CATEGORY_CREATIVE_SYSTEMS.get(category, {})
                open_line = system.get("example_open", "")
                route = system.get("route_name", "campaign route")
                if open_line:
                    example = f"<strong>Example test:</strong> Start with ‘{open_line}’ and run it as a focused {route.lower()} asset this week."
        enriched.append({**item, "example": example})
    return enriched


def build_action_queue(filtered: pd.DataFrame, score_df: pd.DataFrame, insights: Dict[str, Any] | None = None) -> List[Dict]:
    if insights and insights.get("monday_actions"):
        return enrich_action_items(insights.get("monday_actions", [])[:6], insights)

    actions = []
    for category in filtered["category"].dropna().unique():
        snap = category_snapshot(filtered, category, score_df)
        if not snap:
            continue
        actions.append(
            {
                "priority": "P1",
                "title": f"{snap['mosaic_brand']}: move into '{snap['whitespace']}'",
                "copy": (
                    f"Treat this as a category-positioning decision, not just a test. Use one hero {snap['best_format']} for {snap['product']} that makes this theme feel specific and credible."
                ),
            }
        )
    return enrich_action_items(actions[:6], insights)


def build_creative_map_df(snap: Dict) -> pd.DataFrame:
    mid_theme = snap["second_theme"] if snap["second_theme"] != snap["crowded_theme"] else "doctor authority"
    return pd.DataFrame(
        [
            {
                "Theme": snap["crowded_theme"],
                "Market Saturation": "High",
                "Opportunity": "Avoid leading with this unless Mosaic has materially better proof.",
            },
            {
                "Theme": mid_theme,
                "Market Saturation": "Medium",
                "Opportunity": "Refine if the brand can add sharper interpretation or stronger evidence.",
            },
            {
                "Theme": snap["whitespace"],
                "Market Saturation": "Low",
                "Opportunity": "Own this lane before the category normalises it.",
            },
        ]
    )


def build_studio_briefs(filtered: pd.DataFrame, score_df: pd.DataFrame, insights: Dict[str, Any] | None = None) -> List[Dict]:
    briefs: List[Dict] = []
    categories = filtered["category"].dropna().unique().tolist()

    if insights and insights.get("creative_briefs"):
        for category in categories:
            brief = get_segment_brief(insights, category)
            if not brief:
                continue
            seg = get_segment_insight(insights, category)
            creative_map = pd.DataFrame(brief.get("creative_map", []))
            brand = brief.get("brand", seg.get("brand", "Mosaic"))
            product = verified_product_name(brand, brief.get("product", seg.get("product", "Focus product")))
            briefs.append(
                {
                    "segment": brief.get("segment", category),
                    "brand": brand,
                    "product": product,
                    "priority": brief.get("priority", "P1"),
                    "route_name": brief.get("route_name", "Strategy route"),
                    "asset_type": seg.get("best_format", "creative"),
                    "platform": brief.get("platform", seg.get("platform", "Instagram")),
                    "title": brief.get("title", f"{category} brief"),
                    "hook": brief.get("hook", seg.get("market_read", "")),
                    "category_pattern": brief.get("category_pattern", seg.get("category_pattern", "")),
                    "why_it_happens": brief.get("why_it_happens", seg.get("why_it_happens", "")),
                    "strategic_implication": brief.get("strategic_implication", seg.get("strategic_implication", "")),
                    "creative_direction": brief.get("creative_direction", seg.get("creative_direction", "")),
                    "execution_notes": brief.get("execution_notes", seg.get("execution_notes", [])),
                    "brief": brief.get("brief", ""),
                    "why_this_now": brief.get("why_this_now", seg.get("why_now", "")),
                    "proof_stack": brief.get("proof_stack", []),
                    "opening_line": brief.get("opening_line", ""),
                    "cta": brief.get("cta", ""),
                    "do_not": brief.get("do_not", ""),
                    "creative_map": creative_map,
                    "market_read": seg.get("market_read", brief.get("hook", "")),
                    "opportunity": seg.get("opportunity", ""),
                    "next_move": seg.get("next_move", brief.get("cta", "")),
                    "campaign_pressure": extract_campaign_pressure(brief.get("category_pattern") or brief.get("hook") or seg.get("market_read", "")),
                }
            )
        if briefs:
            briefs.sort(key=lambda x: (-float(x.get("campaign_pressure", 0) or 0), x.get("brand", "")))
            for idx, item in enumerate(briefs, 1):
                item["campaign_rank"] = idx
                item["priority_tier"] = item.get("priority_tier") or item.get("priority") or campaign_priority_tier(idx)
            return briefs

    for category in categories:
        snap = category_snapshot(filtered, category, score_df)
        if not snap:
            continue
        creative_system = CATEGORY_CREATIVE_SYSTEMS.get(category, {})
        brand = snap["mosaic_brand"]
        briefs.append(
            {
                "segment": category,
                "brand": brand,
                "product": verified_product_name(brand, snap["product"]),
                "priority": "P1",
                "route_name": creative_system.get("route_name", "Problem-solution clarity"),
                "asset_type": creative_system.get("asset_type", "video"),
                "platform": snap["launch_platform"],
                "title": f"[{brand}] {verified_product_name(brand, snap['product'])} brief",
                "hook": "",
                "category_pattern": "",
                "why_it_happens": "",
                "strategic_implication": "",
                "creative_direction": "",
                "execution_notes": [],
                "brief": "",
                "why_this_now": "",
                "proof_stack": [],
                "opening_line": creative_system.get("example_open", ""),
                "cta": "",
                "do_not": "",
                "creative_map": build_creative_map_df(snap),
                "market_read": "",
                "opportunity": "",
                "next_move": "",
                "campaign_pressure": float(snap.get("crowded_share", 0) or 0),
            }
        )
    briefs.sort(key=lambda x: (-float(x.get("campaign_pressure", 0) or 0), x.get("brand", "")))
    for idx, item in enumerate(briefs, 1):
        item["campaign_rank"] = idx
        item["priority_tier"] = item.get("priority_tier") or item.get("priority") or campaign_priority_tier(idx)
    return briefs



def render_decode_cards(cards: List[Dict]):
    if not cards:
        st.info("No decoded market activity available for the current filters.")
        return

    cols = st.columns(len(cards))
    for col, card in zip(cols, cards):
        with col:
            with st.container(border=True):
                st.caption(card.get("kicker", "Signal"))
                st.markdown(f"**{card.get('title', '')}**")
                st.write(card.get("copy", ""))
                if card.get("subcopy"):
                    st.markdown(f"<div style='color:#c5d1ee;font-size:.94rem;line-height:1.5;margin-top:.45rem'>{card['subcopy']}</div>", unsafe_allow_html=True)
                if card.get("tag"):
                    st.markdown(f"<div style='margin-top:.7rem;display:inline-block;padding:.28rem .55rem;border-radius:999px;background:rgba(126,180,255,.10);border:1px solid rgba(126,180,255,.18);color:#b9d7ff;font-size:.78rem'>{card['tag']}</div>", unsafe_allow_html=True)


def prettify_format_label(value: str) -> str:
    text = str(value or "creative").replace("_", " ").replace("-", " ").strip()
    mapping = {
        "static image": "Static image",
        "video": "Video",
        "carousel": "Carousel",
    }
    return mapping.get(text.lower(), text.title() if text else "Creative")


def render_studio_map_html(creative_map) -> str:
    if isinstance(creative_map, pd.DataFrame):
        rows = creative_map.to_dict(orient="records")
    elif isinstance(creative_map, list):
        rows = creative_map
    else:
        rows = []
    if not rows:
        return '<div style="color:#9fb0d7; line-height:1.55;">Creative map unavailable.</div>'

    cards = []
    for row in rows:
        saturation = str(row.get("saturation") or row.get("Market Saturation") or "Medium").strip()
        theme = html.escape(str(row.get("theme") or row.get("Theme") or "Open lane").strip())
        action = html.escape(str(row.get("action") or row.get("Opportunity") or "").strip())
        pill_class = {"high": "studio-map-pill-high", "medium": "studio-map-pill-medium", "low": "studio-map-pill-low"}.get(saturation.lower(), "studio-map-pill-medium")
        cards.append(
            f'<div class="studio-map-card"><div class="studio-map-top"><div class="studio-map-theme">{theme}</div><div class="studio-map-pill {pill_class}">{html.escape(saturation)}</div></div><div style="color:#cad5ee; line-height:1.55; font-size:.94rem;">{action}</div></div>'
        )
    return '<div class="studio-map-grid">' + ''.join(cards) + '</div>'




def infer_format_reason(format_name: str, route_name: str = "") -> str:
    fmt = str(format_name or "").lower()
    route = str(route_name or "").lower()
    if "carousel" in fmt:
        return "Carousel gives the team enough room to teach one idea at a time, sequence proof cleanly, and make the product role obvious before the CTA."
    if "static" in fmt:
        return "Static image works best when the job is to simplify one idea quickly and make the buyer understand the internal pattern at a glance."
    if "video" in fmt:
        return "Video gives the team enough room to establish the tension, explain the mechanism, and show the product in use before asking for action."
    if "authority" in route:
        return "This format helps the brand look structured and trustworthy rather than generic."
    return "Use the first asset as a controlled read on message clarity, not just click hunger."


def infer_platform_reason(platform_name: str, category_pattern: str = "") -> str:
    platform = str(platform_name or "").lower()
    if "facebook" in platform:
        return "Facebook is the better first surface when the creative needs a little more room to teach, reassure, and explain the routine without feeling rushed."
    if "instagram" in platform:
        return "Instagram is the right first surface when the opening line needs to earn attention fast and the product can be made legible within the first few beats."
    return polish_strategy_text(category_pattern) or "Start where the team can run a tightly controlled first test."


def concise_first_test(brief: Dict) -> str:
    opening = polish_strategy_text(brief.get("opening_line") or "")
    route = str(brief.get("route_name") or "strategy route").strip().lower()
    if opening:
        return f"Open with ‘{opening}’ and keep the body stable so the team is testing the opening lens, not rewriting the whole story."
    return f"Run one controlled first-pass asset around the {route} route and keep the proof body stable."

def render_studio_brief(brief: Dict):
    rank = int(brief.get("campaign_rank") or 0)
    priority_tier = brief.get("priority_tier") or brief.get("priority") or campaign_priority_tier(rank if rank else 3)
    brand = brief.get("brand", "—")
    product = verified_product_name(brand, brief.get("product", "—"))
    route_name = brief.get("route_name", "—")
    platform = brief.get("platform", "—")
    lead_format = prettify_format_label(brief.get("asset_type") or brief.get("best_format") or "creative")
    pressure = brief.get("campaign_pressure") or extract_campaign_pressure(brief.get("category_pattern") or brief.get("hook") or brief.get("market_read") or "")

    meta_cards = [
        ("🧩 Segment", brief.get("segment", "—")),
        ("🏷 Brand", brand),
        ("🧴 Focus product", product),
        ("🏁 Campaign rank", f"#{rank} this week" if rank else "—"),
        ("🚦 Priority tier", priority_tier),
        ("🛣 Creative route", route_name),
    ]
    meta_html = "".join(
        [
            f'<div class="studio-meta-card"><div class="studio-meta-label">{label}</div><div class="studio-meta-value">{html.escape(str(value))}</div></div>'
            for label, value in meta_cards
        ]
    )

    badges = [f"📍 Launch platform: {platform}", f"🎬 Lead format: {lead_format}"]
    if pressure:
        badges.append(f"🌡 Category pressure: ~{round(float(pressure))}%")

    st.markdown('<div class="studio-brief-shell">', unsafe_allow_html=True)
    st.markdown(f"### {brand}: {brief.get('segment', 'Segment')}")
    title = polish_strategy_text(brief.get("title", ""))
    if title:
        prefix = f"Rank #{rank} • " if rank else ""
        st.markdown(f'<div class="studio-header-kicker">{html.escape(prefix + title)}</div>', unsafe_allow_html=True)

    hook_copy = polish_strategy_text(brief.get("hook") or brief.get("category_pattern") or brief.get("market_read") or "")
    if hook_copy:
        st.markdown(f'<div class="studio-mini-note"><strong>Weekly brief lens:</strong> {html.escape(hook_copy)}</div>', unsafe_allow_html=True)

    st.markdown(f'<div class="studio-meta-grid">{meta_html}</div>', unsafe_allow_html=True)
    st.markdown('<div class="studio-badge-row">' + ''.join([f'<div class="studio-badge">{html.escape(x)}</div>' for x in badges]) + '</div>', unsafe_allow_html=True)

    p1, p2 = st.columns(2, gap="large")
    with p1:
        render_text_card("🧠 Category pattern", html_text_block(brief.get("category_pattern") or brief.get("market_read") or ""))
        render_text_card("🔎 Why it happens", html_text_block(brief.get("why_it_happens") or brief.get("opportunity") or ""))
    with p2:
        render_text_card("🎯 Strategic implication", html_text_block(brief.get("strategic_implication") or brief.get("brief") or ""))
        render_text_card("⏰ Why now", html_text_block(brief.get("why_this_now") or brief.get("next_move") or ""))

    direction_html = html_text_block(brief.get("creative_direction") or brief.get("brief") or "")
    if brief.get("opening_line"):
        direction_html += f'<div class="studio-callout-line"><strong>Suggested opening:</strong> {html.escape(polish_strategy_text(brief["opening_line"]))}</div>'
    if brief.get("cta"):
        direction_html += f'<div class="studio-callout-line"><strong>CTA / launch move:</strong> {html.escape(polish_strategy_text(brief["cta"]))}</div>'

    a1, a2 = st.columns(2, gap="large")
    with a1:
        render_text_card("✍️ Creative direction", direction_html, tone="accent")
    with a2:
        map_html = render_studio_map_html(brief.get("creative_map"))
        st.markdown(f'<div class="studio-text-card studio-text-card--map"><div class="studio-card-title">🗺 Creative map</div><div class="studio-card-body">{map_html}</div></div>', unsafe_allow_html=True)

    b1, b2 = st.columns(2, gap="large")
    with b1:
        render_text_card("🧪 Execution notes", html_bullet_list(brief.get("execution_notes", []) or [], "No execution notes available."), compact=True)
        render_text_card("✅ Proof stack", html_bullet_list(brief.get("proof_stack", []) or [], "No proof stack available."), compact=True)
    with b2:
        deploy_html = (
            f'<div class="studio-deploy-stack">'
            f'<div class="studio-deploy-chip"><strong>Why this platform:</strong> {html.escape(infer_platform_reason(platform, brief.get("category_pattern") or brief.get("hook") or ""))}</div>'
            f'<div class="studio-deploy-chip"><strong>Why this format:</strong> {html.escape(infer_format_reason(lead_format, route_name))}</div>'
            f'<div class="studio-deploy-chip"><strong>First test to run:</strong> {html.escape(concise_first_test(brief))}</div>'
            f'</div>'
        )
        render_text_card("🚀 Deployment logic", deploy_html, compact=True)
        render_text_card("🚫 Avoid", html_text_block(brief.get("do_not") or "No avoid note available."), compact=True)

    next_move = polish_strategy_text(brief.get("next_move") or brief.get("cta") or "")
    if next_move:
        st.markdown(f'<div class="studio-next-move"><div class="studio-next-move-title">🚀 Next move</div><div style="color:#e6ecff; line-height:1.62;">{html.escape(next_move)}</div></div>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)



def build_leaderboard_table(score_df: pd.DataFrame, filtered: pd.DataFrame) -> pd.DataFrame:
    if score_df.empty:
        return pd.DataFrame()

    classified_rate = (
        filtered.groupby("brand")
        .apply(lambda x: round((x["primary_theme"].ne("other / unclassified").sum() / len(x)) * 100, 1))
        .rename("Classified rate %")
        .reset_index()
    )

    table = score_df.merge(classified_rate, on="brand", how="left")
    table = table[
        ["brand", "war_score", "activity", "survival", "repetition", "opportunity", "Classified rate %"]
    ].copy()
    table.columns = [
        "Brand",
        "War Score",
        "Ad Volume",
        "Avg. Live Days",
        "Message Repetition %",
        "Whitespace Score",
        "Classified rate %",
    ]
    table["Avg. Live Days"] = table["Avg. Live Days"].round(1)
    return table


def build_long_ads_table(filtered: pd.DataFrame) -> pd.DataFrame:
    if filtered.empty:
        return pd.DataFrame()

    long_ads = filtered.sort_values(["ad_age_days", "start_date"], ascending=[False, False]).head(12).copy()
    return pd.DataFrame(
        {
            "Brand": long_ads["brand"],
            "Category": long_ads["category"],
            "Format": long_ads["format"],
            "Theme": long_ads["primary_theme"],
            "Live days": long_ads["ad_age_days"].round(0).astype(int),
            "Platform": long_ads["platform"],
            "Ad link": long_ads["url"],
        }
    )


def build_explorer_table(filtered: pd.DataFrame) -> pd.DataFrame:
    if filtered.empty:
        return pd.DataFrame()

    display_df = filtered.sort_values(["start_date", "ad_age_days"], ascending=[False, False]).copy()
    return pd.DataFrame(
        {
            "brand": display_df["brand"],
            "category": display_df["category"],
            "format": display_df["format"],
            "primary_theme": display_df["primary_theme"],
            "Start date": display_df["start_date"].dt.date.astype(str),
            "Live": display_df["ad_age_days"].round(0).astype(int),
            "platform": display_df["platform"],
            "ad_text": display_df["ad_text"],
            "url": display_df["url"],
        }
    )


def build_top_ads_table(top_ads: pd.DataFrame) -> pd.DataFrame:
    if top_ads.empty:
        return pd.DataFrame()

    df = top_ads.head(20).copy()
    return pd.DataFrame(
        {
            "Brand": df["brand"],
            "Category": df["category"],
            "Format": df["format"],
            "Theme": df["primary_theme"],
            "Live days": df["ad_age_days"].round(0).astype(int),
            "Proxy score": df["performance_proxy_score"].round(1),
            "Platform": df["platform"],
            "Ad link": df["url"],
        }
    )


def assistant_answer(question: str, df: pd.DataFrame, score_df: pd.DataFrame) -> str:
    query = (question or "").strip()
    if not query:
        return "Type a competitor name to see its summary."
    if df.empty:
        return "No competitor data is loaded in the current filtered view."

    brands = sorted(df["brand"].dropna().unique().tolist())
    q = query.lower()
    matched = None

    for brand in brands:
        if q == brand.lower() or q in brand.lower() or brand.lower() in q:
            matched = brand
            break

    if not matched:
        return "I couldn't find that competitor in the current filtered view."

    brand_df = df[df["brand"] == matched].copy()
    brand_ex = explode_themes(brand_df)
    row = score_df[score_df["brand"] == matched]

    ad_count = len(brand_df)
    category = mode_or(brand_df["category"], "Unknown")
    avg_days = round(float(brand_df["ad_age_days"].mean()), 1) if not brand_df.empty else 0
    longest_days = int(brand_df["ad_age_days"].max()) if not brand_df.empty else 0
    top_format = mode_or(brand_df[brand_df["format"] != "unknown"]["format"], "Creative")
    theme_ex = brand_ex[brand_ex["theme"] != "other / unclassified"]
    top_theme = mode_or(theme_ex["theme"], "other / unclassified")
    war_score = f"{float(row.iloc[0]['war_score']):.1f}" if not row.empty else "N/A"

    return (
        f"### {matched}\n"
        f"- **Category:** {category}\n"
        f"- **Tracked ads:** {ad_count}\n"
        f"- **War Score:** {war_score}\n"
        f"- **Average live days:** {avg_days}\n"
        f"- **Longest-running ad:** {longest_days} days\n"
        f"- **Leading format:** {top_format}\n"
        f"- **Leading theme:** {top_theme}\n"
        f"- **Next read:** Use Battlefield for pattern read and Creative Studio for the counter-move."
    )


def render_assistant_tab(filtered: pd.DataFrame, score_df: pd.DataFrame):
    st.markdown("## Ask Mosaic")
    st.caption("Type a competitor name only.")

    if "warroom_chat" not in st.session_state:
        st.session_state.warroom_chat = [
            {
                "role": "assistant",
                "content": "Type a competitor name like Traya, Power Gummies, Pilgrim, Mother Sparsh, or Mars by GHC.",
            }
        ]

    for msg in st.session_state.warroom_chat:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_q = st.chat_input("Type a competitor name", key="competitor_lookup_input")
    if user_q:
        st.session_state.warroom_chat.append({"role": "user", "content": user_q})
        answer = assistant_answer(user_q, filtered, score_df)
        st.session_state.warroom_chat.append({"role": "assistant", "content": answer})
        st.rerun()


def main():
    apply_custom_css()

    df = load_ads()
    competitors = load_competitors()
    insights_payload = load_insights()

    if df.empty:
        st.error("No structured ad data found. Run scraper.py, processor.py, and insights.py first.")
        st.stop()

    filtered = filter_ads(df)

    if st.session_state.get("trigger_brand_rain", False):
        trigger_brand_rain()
        st.session_state["trigger_brand_rain"] = False

    score_df = compute_brand_scores(filtered)
    scoped = scoped_insights(insights_payload, filtered["category"].dropna().unique().tolist())
    opp_score = scoped.get("overview", {}).get("opportunity_meter") if scoped else None
    if opp_score is None:
        opp_score, _fallback_misses = opportunity_meter(filtered)
    misses = scoped.get("gap_detection") if scoped else None
    if misses is None:
        _opp_unused, misses = opportunity_meter(filtered)
    top_ads = compute_top_ads(filtered)
    total_ads = len(filtered)
    brands_count = int(filtered["brand"].nunique()) if not filtered.empty else 0
    categories_count = int(filtered["category"].nunique()) if not filtered.empty else 0
    lead_format = mode_or(filtered[filtered["format"] != "unknown"]["format"], "video")

    render_mosaic_banner()

    st.markdown(
        f"""
        <div class="hero">
            <div class="eyebrow">Mosaic Wellness Portfolio Command Centre</div>
            <div class="hero-title">Competitor Ad War Room</div>
            <div class="chip-row">
                <div class="chip">{brands_count} brands live</div>
                <div class="chip">{total_ads} ads tracked</div>
                <div class="chip">{categories_count} categories</div>
                <div class="chip">{lead_format.title()} currently leads the format mix</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Tracked Ads", f"{total_ads}", "Live ads in the current filtered view.")
    with c2:
        metric_card("Competitors", f"{brands_count}", "Unique competitors visible right now.")
    with c3:
        avg_live = round(float(filtered["ad_age_days"].mean()), 1) if total_ads else 0
        metric_card("Avg. Live Days", f"{avg_live}", "Longer survival is a useful performance signal.")
    with c4:
        metric_card("Opportunity Meter", f"{opp_score}", "Higher means more whitespace is still open.")

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
    render_competitor_cheat_sheet(filtered, score_df, competitors)
    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    overview_tab, battlefield_tab, whitespace_tab, explorer_tab, creative_tab, ask_tab = st.tabs(
        ["Overview", "Battlefield", "Whitespace", "Explorer", "Creative Studio", "Ask Mosaic"]
    )

    with overview_tab:
        st.markdown("## Executive read")
        render_battle_card("Consultant view", build_consultant_summary(filtered, score_df, scoped), "What matters now")

        st.markdown("## Decoded market activity")
        render_decode_cards(build_overview_decode_cards(filtered, score_df, scoped))

        st.markdown("## Action queue")
        st.caption("Priority actions to brief this week, with one concrete example so the team can move from recommendation to creative test faster.")
        for item in build_action_queue(filtered, score_df, scoped):
            render_battle_card(item["title"], item["copy"], item["priority"], item.get("example", ""))

    with battlefield_tab:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("## Creative mix by category")
            fmt_chart = build_format_chart(filtered)
            if fmt_chart is not None:
                st.altair_chart(fmt_chart, use_container_width=True)
            else:
                st.info("No format data available.")

        with c2:
            st.markdown("## Dominant message themes")
            theme_chart = build_theme_chart(filtered)
            if theme_chart is not None:
                st.altair_chart(theme_chart, use_container_width=True)
            else:
                st.info("No classified theme data available.")

        st.markdown("## Creative dominance leaderboard")
        leaderboard = build_leaderboard_table(score_df, filtered)
        if leaderboard.empty:
            st.info("No leaderboard data available.")
        else:
            st.dataframe(leaderboard, use_container_width=True, hide_index=True)

        st.markdown("## Longest-running ads")
        long_ads = build_long_ads_table(filtered)
        if long_ads.empty:
            st.info("No long-running ads available.")
        else:
            st.dataframe(long_ads, use_container_width=True, hide_index=True)

    with whitespace_tab:
        st.markdown("## Open lanes")
        if misses:
            for miss in misses[:6]:
                render_battle_card("Whitespace unlock", miss, "Opportunity")
        else:
            render_battle_card(
                "Whitespace unlock",
                "The visible classified themes are covering most expected lanes in the current filter view.",
                "Opportunity",
            )

        st.markdown("## Opportunity meter")
        st.progress(min(max(opp_score / 100, 0.0), 1.0), text=f"Opportunity Meter: {round(opp_score)}/100 — {round(opp_score)}% loaded")

    with explorer_tab:
        st.markdown("## Explorer")
        explorer_df = build_explorer_table(filtered)
        if explorer_df.empty:
            st.info("No ads match the current filters.")
        else:
            st.dataframe(explorer_df, use_container_width=True, hide_index=True)

        st.markdown("## Top ads snapshot")
        top_df = build_top_ads_table(top_ads)
        if top_df.empty:
            st.info("No top ads available.")
        else:
            st.dataframe(top_df, use_container_width=True, hide_index=True)

    with creative_tab:
        st.markdown("## Creative Studio")
        st.markdown(
            f"""
            <div class="studio-intro">
                <div class="studio-kicker">Weekly campaign ideas</div>
                <div class="studio-title">Weekly campaign ideas built from live market activity, format survival, and message whitespace.</div>
                <div class="studio-subtitle">Use this studio as a working brief for growth, design, and copy teams. Each card translates what the category is doing, why that pattern exists, and what Mosaic should ship next.</div>
                <div class="studio-signal-strip">
                    <div class="studio-signal-chip">📊 {total_ads} tracked ads</div>
                    <div class="studio-signal-chip">🏷 {brands_count} brands in view</div>
                    <div class="studio-signal-chip">🧭 {categories_count} categories active</div>
                    <div class="studio-signal-chip">⚡ Opportunity meter: {round(opp_score)}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        briefs = build_studio_briefs(filtered, score_df, scoped)
        if not briefs:
            st.info("No creative briefs available for the current filtered view.")
        else:
            for brief in briefs:
                render_studio_brief(brief)

    with ask_tab:
        render_assistant_tab(filtered, score_df)


if __name__ == "__main__":
    main()
