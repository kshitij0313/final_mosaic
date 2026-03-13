from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pandas as pd

from config import EXPECTED_THEMES_BY_CATEGORY, MOSAIC_PRODUCTS, PROCESSED_DIR
from utils import parse_theme_list, stable_unique

INPUT_PATH = PROCESSED_DIR / "structured_ads.csv"
OUTPUT_JSON = PROCESSED_DIR / "insights_summary.json"
OUTPUT_TOP_ADS = PROCESSED_DIR / "top_ads.csv"
OUTPUT_BRIEF = PROCESSED_DIR / "weekly_brief.txt"

THEME_COMMENTARY = {
    "discount / offer": "Price is being used as a substitute for persuasion more often than it should be.",
    "doctor authority": "Authority is available, but few brands translate it into consumer clarity.",
    "ugc testimonial": "Peer proof is credible only when it sounds observed rather than overproduced.",
    "hair loss": "Hair-loss messaging still earns attention, but the scripts are becoming easier to predict.",
    "hormonal health": "The phrase is familiar enough now that explanation matters more than repetition.",
    "sleep / stress": "This remains usable territory, but only when the product role is concrete.",
    "parenting pain point": "The category often validates the stress before it explains the cause.",
    "emotional storytelling": "Warmth is plentiful. Distinction is not.",
    "protein / nutrition": "The more clinical the category becomes, the more exposed weak proof looks.",
    "skin glow / brightening": "Glow language is now a commodity unless the reason-to-believe is sharper.",
    "natural / ayurvedic": "Heritage helps, but heritage alone no longer creates preference.",
    "gut health": "Good explainers can still build both memory and conversion here.",
    "other / unclassified": "The category is spending into a familiar story without sharpening its meaning.",
}

CATEGORY_PLAYBOOK = {
    "Men's wellness": {
        "lens": "diagnosis credibility",
        "route_name": "Mechanism-first diagnosis",
        "product_fit_themes": [
            "hair loss",
            "doctor authority",
            "ugc testimonial",
            "sleep / stress",
            "natural / ayurvedic",
        ],
        "bad_fit_themes": [
            "weight management",
            "skin glow / brightening",
            "parenting pain point",
        ],
        "opening_line": "Hair fall rarely begins when you notice it. The underlying trigger has usually been building for months.",
        "proof_stack": [
            "Show the cause or mechanism early, before lifestyle framing takes over.",
            "Use one believable consumer observation, not a miracle-story arc.",
            "Make the product routine visible by the midpoint of the asset.",
        ],
        "do_not": "Do not borrow broad male-fitness language if the product is solving a hair-loss problem.",
    },
    "Women's wellness": {
        "lens": "symptom simplification",
        "route_name": "Symptom-map authority",
        "product_fit_themes": [
            "hormonal health",
            "doctor authority",
            "sleep / stress",
            "gut health",
            "ugc testimonial",
        ],
        "bad_fit_themes": [
            "skin glow / brightening",
            "weight management",
            "hair loss",
        ],
        "opening_line": "Irregular cycles, bloating, acne, and hair fall often look separate on the surface. Buyers need help seeing the same internal pattern.",
        "proof_stack": [
            "Map the symptom cluster before introducing the product.",
            "Use one authority cue or formulation logic frame to anchor credibility.",
            "Keep the claim hierarchy tied to PCOS relevance, not beauty spillover.",
        ],
        "do_not": "Do not solve a hormonal brief with cosmetic shorthand or generic empowerment copy.",
    },
    "Baby care": {
        "lens": "parent education",
        "route_name": "Education before reassurance",
        "product_fit_themes": [
            "gut health",
            "parenting pain point",
            "doctor authority",
            "emotional storytelling",
            "ugc testimonial",
        ],
        "bad_fit_themes": [
            "hair loss",
            "weight management",
            "skin glow / brightening",
            "protein / nutrition",
        ],
        "opening_line": "Many baby digestion ads begin with parent anxiety. Very few pause long enough to explain what may actually be happening.",
        "proof_stack": [
            "Translate the parent problem into plain-language explanation first.",
            "Show the product role early without turning the ad into a hard sell.",
            "Use reassurance as support for the explanation, not as the whole message.",
        ],
        "do_not": "Do not lead with panic, guilt, or adult-health framing when the brand should sound calm and legible.",
    },
}


def load_data() -> pd.DataFrame:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"{INPUT_PATH} not found. Run processor.py first.")

    df = pd.read_csv(INPUT_PATH)
    if df.empty:
        raise ValueError("structured_ads.csv is empty.")

    df["start_date"] = pd.to_datetime(df.get("start_date"), errors="coerce")
    df["ad_age_days"] = pd.to_numeric(df.get("ad_age_days"), errors="coerce").fillna(0)
    df["text_length"] = pd.to_numeric(df.get("text_length"), errors="coerce").fillna(0)
    df["theme_count"] = pd.to_numeric(df.get("theme_count"), errors="coerce").fillna(0)
    df["theme_list"] = df["theme_list"].apply(parse_theme_list)
    df["primary_theme"] = df.get("primary_theme", "").fillna("other / unclassified").astype(str)
    df["format"] = df.get("format", "").fillna("unknown").astype(str).str.lower()
    df["brand"] = df.get("brand", "").fillna("Unknown").astype(str)
    df["category"] = df.get("category", "").fillna("Other").astype(str)
    df["platform"] = df.get("platform", "").fillna("Unknown").astype(str)
    df["url"] = df.get("url", "").fillna("").astype(str)
    df["ad_text"] = df.get("ad_text", "").fillna("").astype(str)
    return df



def explode_themes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["theme_list"] = out["theme_list"].apply(lambda x: x or ["other / unclassified"])
    return out.explode("theme_list").rename(columns={"theme_list": "theme"})



def pct(part: float, whole: float) -> float:
    return round((part / whole) * 100, 1) if whole else 0.0



def norm(series: pd.Series) -> pd.Series:
    if series.max() == series.min():
        return pd.Series([50.0] * len(series), index=series.index)
    return (series - series.min()) / (series.max() - series.min()) * 100



def safe_mode(series: pd.Series, default: str = "unknown") -> str:
    s = series.dropna()
    if s.empty:
        return default
    m = s.mode()
    return str(m.iloc[0]) if not m.empty else default



def compute_brand_scores(df: pd.DataFrame) -> pd.DataFrame:
    ex = explode_themes(df)
    g = df.groupby("brand")
    activity = g.size().rename("activity")
    diversity = g["format"].nunique().rename("diversity")
    survival = g["ad_age_days"].mean().rename("survival")
    theme_diversity = ex.groupby("brand")["theme"].nunique().rename("theme_diversity")
    dominant_share = (
        ex.groupby(["brand", "theme"]).size().groupby(level=0).max()
        / ex.groupby("brand").size()
    )
    repetition = (dominant_share * 100).rename("repetition")

    score_df = pd.concat(
        [activity, diversity, survival, theme_diversity, repetition], axis=1
    ).fillna(0).reset_index()

    score_df["opportunity"] = (100 - score_df["repetition"]).clip(lower=0)
    score_df["war_score"] = (
        0.30 * norm(score_df["activity"])
        + 0.25 * norm(score_df["survival"])
        + 0.20 * norm(score_df["diversity"])
        + 0.15 * norm(score_df["theme_diversity"])
        + 0.10 * score_df["opportunity"]
    ).round(1)

    return score_df.sort_values("war_score", ascending=False)



def compute_top_ads(df: pd.DataFrame) -> pd.DataFrame:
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



def get_platform(meta: Dict[str, Any]) -> str:
    if "platforms" in meta and meta["platforms"]:
        return meta["platforms"][0]
    if "platform" in meta and meta["platform"]:
        return meta["platform"]
    return "Instagram"



def get_products(meta: Dict[str, Any]) -> List[str]:
    products = meta.get("products", [])
    if isinstance(products, list) and products:
        return products
    if isinstance(products, str) and products.strip():
        return [products]
    return ["Hero Product"]



def get_segment_leader(cat_df: pd.DataFrame, score_df: pd.DataFrame) -> Tuple[str, float]:
    brands = cat_df["brand"].dropna().unique().tolist()
    sub = score_df[score_df["brand"].isin(brands)].sort_values("war_score", ascending=False)
    if sub.empty:
        return "Unknown", 0.0
    row = sub.iloc[0]
    return str(row["brand"]), float(row["war_score"])



def get_top_theme(cat_ex: pd.DataFrame) -> Tuple[str, int, float]:
    counts = cat_ex[cat_ex["theme"] != "other / unclassified"]["theme"].value_counts()
    if counts.empty:
        return "other / unclassified", 0, 0.0
    theme = str(counts.index[0])
    count = int(counts.iloc[0])
    share = pct(count, counts.sum())
    return theme, count, share



def get_second_theme(cat_ex: pd.DataFrame, fallback: str = "doctor authority") -> str:
    counts = cat_ex[cat_ex["theme"] != "other / unclassified"]["theme"].value_counts()
    if len(counts) > 1:
        return str(counts.index[1])
    return fallback



def get_best_format(cat_df: pd.DataFrame) -> Tuple[str, float]:
    fmt_survival = (
        cat_df[cat_df["format"] != "unknown"]
        .groupby("format")["ad_age_days"].mean()
        .sort_values(ascending=False)
    )
    if fmt_survival.empty:
        return "video", 0.0
    return str(fmt_survival.index[0]), round(float(fmt_survival.iloc[0]), 1)



def choose_gap_theme(category: str, cat_ex: pd.DataFrame) -> str:
    expected = [t.lower() for t in EXPECTED_THEMES_BY_CATEGORY.get(category, [])]
    present_counts = cat_ex["theme"].astype(str).str.lower().value_counts().to_dict()
    playbook = CATEGORY_PLAYBOOK.get(category, {})
    preferred = [t.lower() for t in playbook.get("product_fit_themes", [])]
    bad_fit = set(t.lower() for t in playbook.get("bad_fit_themes", []))

    preferred_expected = [t for t in preferred if t in expected]
    ordered_candidates = preferred_expected + [
        t for t in expected if t not in preferred_expected and t not in bad_fit
    ]

    for theme in ordered_candidates:
        if present_counts.get(theme, 0) == 0:
            return theme

    if ordered_candidates:
        return min(ordered_candidates, key=lambda t: present_counts.get(t, 0))

    return "doctor authority"



def opportunity_meter(df: pd.DataFrame) -> Tuple[float, List[str], List[Dict[str, Any]]]:
    ex = explode_themes(df)
    visible_categories = set(df["category"].dropna().unique())

    misses: List[str] = []
    miss_records: List[Dict[str, Any]] = []
    total = 0
    missing = 0

    for category, expected in EXPECTED_THEMES_BY_CATEGORY.items():
        if category not in visible_categories:
            continue

        cat_themes = set(ex[ex["category"] == category]["theme"].astype(str).str.lower())
        playbook = CATEGORY_PLAYBOOK.get(category, {})
        bad_fit = set(t.lower() for t in playbook.get("bad_fit_themes", []))

        for theme in expected:
            total += 1
            if theme.lower() not in cat_themes:
                missing += 1
                if theme.lower() not in bad_fit:
                    misses.append(f"{category}: nobody is really owning '{theme}'.")
                    miss_records.append({"category": category, "theme": theme, "fit": "good"})

    misses = stable_unique(misses)
    return round((missing / total) * 100, 1) if total else 0.0, misses[:8], miss_records



def creative_trends(df: pd.DataFrame, ex: pd.DataFrame) -> List[str]:
    trends: List[str] = []

    fmt_counts = df[df["format"] != "unknown"]["format"].value_counts()
    if not fmt_counts.empty:
        lead_fmt = str(fmt_counts.index[0])
        share = pct(fmt_counts.iloc[0], fmt_counts.sum())
        trends.append(
            f"{lead_fmt.title()} is still the market's default container at {share}% of known-format ads. "
            f"That raises the value of script quality because format matching alone will not create separation."
        )

    by_cat = (
        df[df["format"] != "unknown"]
        .groupby(["category", "format"])
        .size()
        .reset_index(name="count")
    )
    for category in df["category"].dropna().unique():
        sub = by_cat[by_cat["category"] == category].sort_values("count", ascending=False)
        if not sub.empty:
            lead = sub.iloc[0]
            share = pct(lead["count"], sub["count"].sum())
            trends.append(
                f"In {category}, {lead['format']} carries {share}% share of visible volume. "
                f"That tells the team where the category feels comfortable, not necessarily where the next edge sits."
            )

    tf = (
        ex[ex["theme"] != "other / unclassified"]
        .groupby(["theme", "format"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    if not tf.empty:
        top = tf.iloc[0]
        trends.append(
            f"The safest combination in-market right now is '{top['theme']}' delivered through {top['format']}. "
            f"That is useful because it shows exactly where imitation risk is highest."
        )

    return stable_unique(trends)[:5]



def longevity_signals(df: pd.DataFrame, ex: pd.DataFrame) -> List[str]:
    total = len(df)
    if total == 0:
        return []

    long_30 = df[df["ad_age_days"] >= 30]
    long_60 = df[df["ad_age_days"] >= 60]

    signals = [
        f"{pct(len(long_30), total)}% of tracked ads have survived 30+ days and {pct(len(long_60), total)}% have survived 60+ days. "
        f"That is a useful proxy for which creative systems teams still believe are worth funding."
    ]

    if not long_60.empty:
        fmt = long_60[long_60["format"] != "unknown"]["format"].value_counts()
        if not fmt.empty:
            signals.append(
                f"Among 60+ day holdouts, {fmt.index[0]} shows up most often. "
                f"It should be treated as the safest place to study structure, not automatically the best place to copy."
            )

        long_themes = ex[ex["url"].isin(long_60["url"])]["theme"].value_counts()
        if not long_themes.empty:
            signals.append(
                f"The longest-funded message cluster is '{long_themes.index[0]}'. "
                f"Media is continuing to support it, which usually means the story still does a job even if the execution is getting familiar."
            )

    oldest_brand = df.groupby("brand")["ad_age_days"].mean().sort_values(ascending=False)
    if not oldest_brand.empty:
        signals.append(
            f"{oldest_brand.index[0]} has the oldest average live ads at {round(float(oldest_brand.iloc[0]), 1)} days. "
            f"That makes them a pacing benchmark worth reverse-engineering."
        )

    return stable_unique(signals)[:4]



def message_saturation(ex: pd.DataFrame) -> List[str]:
    counts = ex["theme"].value_counts()
    lines: List[str] = []

    for theme, count in counts.head(6).items():
        if theme == "other / unclassified":
            continue
        share = pct(count, len(ex))
        comment = THEME_COMMENTARY.get(theme, "The category is repeating this theme more often than it is refining it.")
        if share >= 18:
            lines.append(f"'{theme}' is now close to category wallpaper at {share}% of theme mentions. {comment}")
        else:
            lines.append(f"'{theme}' is large enough to shape buyer memory at {share}% of theme mentions. {comment}")

    return stable_unique(lines)[:4]



def format_shifts(df: pd.DataFrame) -> List[str]:
    valid = df.dropna(subset=["start_date"]).copy()
    if len(valid) < 8:
        return ["Not enough dated ads yet to call a meaningful format shift."]

    latest = valid["start_date"].max()
    recent = valid[valid["start_date"] >= latest - pd.Timedelta(days=21)]
    older = valid[valid["start_date"] < latest - pd.Timedelta(days=21)]

    if len(recent) < 4 or len(older) < 4:
        return ["The new-vs-old split is still too thin for a confident format-shift read."]

    recent_share = recent[recent["format"] != "unknown"]["format"].value_counts(normalize=True)
    older_share = older[older["format"] != "unknown"]["format"].value_counts(normalize=True)

    deltas = [
        (fmt, round((recent_share.get(fmt, 0) - older_share.get(fmt, 0)) * 100, 1))
        for fmt in sorted(set(recent_share.index).union(set(older_share.index)))
    ]
    deltas.sort(key=lambda x: abs(x[1]), reverse=True)

    lines = []
    for fmt, delta in deltas[:3]:
        if abs(delta) < 6:
            continue
        direction = "up" if delta > 0 else "down"
        lines.append(
            f"{fmt.title()} usage is {direction} {abs(delta)} percentage points in newer ads versus older survivors. "
            f"That usually signals teams are either chasing a new playbook or quietly stepping away from an old one."
        )

    return lines or ["Format mix is relatively stable right now, which means the bigger gains will likely come from better writing rather than a new container."]



def _format_share_text(theme: str, share: float) -> str:
    if theme == "other / unclassified":
        return "a large share of category volume"
    return f"{share}% share of visible theme volume"



def _build_mens_wellness_insight(category: str, brand: str, product: str, platform: str, leader_brand: str, leader_score: float, top_theme: str, top_theme_share: float, second_theme: str, gap_theme: str, best_format: str, best_days: float) -> Dict[str, Any]:
    category_pattern = (
        f"The men's wellness field is drifting toward familiar supplement language. '{top_theme}' now carries {_format_share_text(top_theme, top_theme_share)}, "
        f"which means too much of the market is trying to sound nutritionally credible rather than diagnostically useful."
    )
    why_it_happens = (
        f"{leader_brand} is currently setting the pace with War Score {round(leader_score, 1)}, and that kind of visible leadership often trains the category to repeat the safest script. "
        f"The result is a lot of communication that explains performance and improvement, but less that explains why the problem is happening in the first place."
    )
    strategic_implication = (
        f"For {brand}, the advantage is not louder wellness language. It is diagnosis credibility. Hair-loss buyers are not looking for inspiration first; they are looking for a believable reason to trust the interpretation of the problem."
    )
    creative_direction = (
        f"Build a {best_format} for {platform} that behaves like a diagnosis moment rather than a transformation pitch. Open with a precise hair-fall tension, explain the mechanism cleanly, and introduce {product} as the routine that follows once the cause is understood."
    )
    execution_notes = [
        "Keep the first frame specific enough to sound observed, not generic.",
        "Put mechanism before motivation.",
        f"Treat {second_theme} as secondary support, not the lead narrative.",
        f"Use proof by frame two and keep the product identifiable before the midpoint. {best_format.title()} is averaging about {int(best_days)} live days here, so the format already has survival support.",
    ]
    market_read = (
        f"{leader_brand} is setting the visible pace, but the larger issue is structural: the category is leaning too hard on '{top_theme}'. That makes many ads easy to understand quickly, but also easy to forget."
    )
    opportunity = (
        f"{brand} should move into '{gap_theme}' and make the problem feel diagnosable. That is more ownable for {product} than repeating generic male-wellness language."
    )
    next_move = (
        f"Launch one mechanism-first {best_format} on {platform} with two openings: one diagnosis-led and one testimonial-led, while keeping the proof body stable."
    )
    why_now = (
        f"{second_theme} is starting to build secondary pressure in the category, which means the message range is narrowing. This is the moment to sound more exact than the market average, not more emotional."
    )
    return {
        "category": category,
        "brand": brand,
        "product": product,
        "platform": platform,
        "market_read": market_read,
        "opportunity": opportunity,
        "next_move": next_move,
        "why_now": why_now,
        "gap_theme": gap_theme,
        "top_theme": top_theme,
        "best_format": best_format,
        "best_days": best_days,
        "category_pattern": category_pattern,
        "why_it_happens": why_it_happens,
        "strategic_implication": strategic_implication,
        "creative_direction": creative_direction,
        "execution_notes": execution_notes,
    }



def _build_womens_wellness_insight(category: str, brand: str, product: str, platform: str, leader_brand: str, leader_score: float, top_theme: str, top_theme_share: float, second_theme: str, gap_theme: str, best_format: str, best_days: float) -> Dict[str, Any]:
    category_pattern = (
        f"Women's wellness ads are increasingly compressing multiple symptoms into the shorthand of '{top_theme}'. The phrase is familiar enough to travel quickly, but not specific enough to do much interpretive work."
    )
    why_it_happens = (
        f"{leader_brand} is leading the visible field, and categories under visible leadership often optimise toward recognisable language. That helps volume, but it also pushes complex symptom stories into the same polished summary."
    )
    strategic_implication = (
        f"For {brand}, the win is not to repeat hormonal language more loudly. It is to help the buyer understand why the symptom cluster belongs together. The brand that organises complexity earns authority."
    )
    creative_direction = (
        f"Build a proof-led {best_format} for {platform} that maps symptoms into one internal pattern before introducing {product}. The creative should feel like it is simplifying a confusing story, not decorating it."
    )
    execution_notes = [
        "Connect symptoms visually before making a product claim.",
        "Use one authority cue to anchor the interpretation.",
        f"Do not let {second_theme} take over unless it strengthens the PCOS story.",
        f"Keep the asset clean and diagrammatic. {best_format.title()} is averaging roughly {int(best_days)} live days in this segment, so it has unusually strong staying power when the message is legible.",
    ]
    market_read = (
        f"The category is not short on wellness language; it is short on clarity. '{top_theme}' is being used as a catch-all explanation, which flattens distinct symptom stories into familiar shorthand."
    )
    opportunity = (
        f"{brand} can move into '{gap_theme}' only if it uses that territory to sharpen understanding rather than widen the story. For {product}, explanation is more valuable than aesthetic polish."
    )
    next_move = (
        f"Launch one authority-led {best_format} on {platform} that visualises the symptom relationship and one simpler derivative that turns the same logic into a single-swipe takeaway."
    )
    why_now = (
        f"As '{second_theme}' gains more presence, the category risks sounding even more harmonised. This is exactly when disciplined explanation becomes more valuable than generic wellness tone."
    )
    return {
        "category": category,
        "brand": brand,
        "product": product,
        "platform": platform,
        "market_read": market_read,
        "opportunity": opportunity,
        "next_move": next_move,
        "why_now": why_now,
        "gap_theme": gap_theme,
        "top_theme": top_theme,
        "best_format": best_format,
        "best_days": best_days,
        "category_pattern": category_pattern,
        "why_it_happens": why_it_happens,
        "strategic_implication": strategic_implication,
        "creative_direction": creative_direction,
        "execution_notes": execution_notes,
    }



def _build_baby_care_insight(category: str, brand: str, product: str, platform: str, leader_brand: str, leader_score: float, top_theme: str, top_theme_share: float, second_theme: str, gap_theme: str, best_format: str, best_days: float) -> Dict[str, Any]:
    category_pattern = (
        f"Baby-care creative is leaning hard on reassurance. '{top_theme}' now carries {_format_share_text(top_theme, top_theme_share)}, which means the category is getting very good at recognising the parent's stress and less good at clarifying the cause behind it."
    )
    why_it_happens = (
        f"{leader_brand} is visible enough to shape category behaviour, and reassurance is the easiest script to scale across baby-care problems. That creates emotional readability, but it also makes a lot of ads blur together."
    )
    strategic_implication = (
        f"For {brand}, the value-adding role is not to comfort harder. It is to explain better. A calm educational voice can earn trust precisely because the category is so full of emotional shorthand."
    )
    creative_direction = (
        f"Build an educational {best_format} for {platform} that teaches the parent something useful before it reassures them. Use plain language to explain the problem, then position {product} as the practical next step within the routine."
    )
    execution_notes = [
        "Use simple parent language, not pseudo-clinical jargon.",
        "Make the product role visible early so the explainer does not float away from the brand.",
        f"Use {second_theme} only if it supports understanding rather than sentimentality.",
        f"Carousel is a stable teaching container here, and the current survival signal is about {int(best_days)} live days.",
    ]
    market_read = (
        f"The category is full of caring language, but much of it stops at validation. '{top_theme}' is winning attention because it is easy to recognise, yet that same familiarity is making ads interchangeable."
    )
    opportunity = (
        f"{brand} should move into '{gap_theme}' only where it helps parents understand the problem more clearly. For {product}, explanation is the more defensible lane than reassurance alone."
    )
    next_move = (
        f"Launch one explainer-first {best_format} on {platform}, then cut two short derivatives: one mechanism simplifier and one proof-led reassurance unit."
    )
    why_now = (
        f"As '{second_theme}' builds further pressure, the category has even less narrative room left. That is exactly when a calmer, more legible brand voice can add value."
    )
    return {
        "category": category,
        "brand": brand,
        "product": product,
        "platform": platform,
        "market_read": market_read,
        "opportunity": opportunity,
        "next_move": next_move,
        "why_now": why_now,
        "gap_theme": gap_theme,
        "top_theme": top_theme,
        "best_format": best_format,
        "best_days": best_days,
        "category_pattern": category_pattern,
        "why_it_happens": why_it_happens,
        "strategic_implication": strategic_implication,
        "creative_direction": creative_direction,
        "execution_notes": execution_notes,
    }



def build_category_insight(category: str, cat_df: pd.DataFrame, cat_ex: pd.DataFrame, score_df: pd.DataFrame) -> Dict[str, Any]:
    meta = MOSAIC_PRODUCTS[category]
    brand = meta["brand"]
    product = get_products(meta)[0]
    platform = get_platform(meta)
    leader_brand, leader_score = get_segment_leader(cat_df, score_df)
    top_theme, _, top_theme_share = get_top_theme(cat_ex)
    second_theme = get_second_theme(cat_ex)
    gap_theme = choose_gap_theme(category, cat_ex)
    best_format, best_days = get_best_format(cat_df)

    if category == "Men's wellness":
        return _build_mens_wellness_insight(
            category, brand, product, platform, leader_brand, leader_score,
            top_theme, top_theme_share, second_theme, gap_theme, best_format, best_days,
        )
    if category == "Women's wellness":
        return _build_womens_wellness_insight(
            category, brand, product, platform, leader_brand, leader_score,
            top_theme, top_theme_share, second_theme, gap_theme, best_format, best_days,
        )
    return _build_baby_care_insight(
        category, brand, product, platform, leader_brand, leader_score,
        top_theme, top_theme_share, second_theme, gap_theme, best_format, best_days,
    )



def strategic_insights(df: pd.DataFrame, ex: pd.DataFrame, score_df: pd.DataFrame) -> List[str]:
    lines: List[str] = []
    for category in MOSAIC_PRODUCTS.keys():
        cat_df = df[df["category"] == category]
        cat_ex = ex[ex["category"] == category]
        if cat_df.empty:
            continue
        insight = build_category_insight(category, cat_df, cat_ex, score_df)
        lines.extend([
            insight["category_pattern"],
            insight["strategic_implication"],
            insight["creative_direction"],
        ])
    return stable_unique(lines)[:9]



def build_segment_insights(df: pd.DataFrame, ex: pd.DataFrame, score_df: pd.DataFrame) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for category in MOSAIC_PRODUCTS.keys():
        cat_df = df[df["category"] == category]
        cat_ex = ex[ex["category"] == category]
        if cat_df.empty:
            continue
        items.append(build_category_insight(category, cat_df, cat_ex, score_df))
    return items



def generate_creative_briefs(df: pd.DataFrame, ex: pd.DataFrame, score_df: pd.DataFrame, misses: List[str]) -> List[Dict[str, Any]]:
    briefs: List[Dict[str, Any]] = []

    for category in MOSAIC_PRODUCTS.keys():
        cat_df = df[df["category"] == category]
        cat_ex = ex[ex["category"] == category]
        if cat_df.empty:
            continue

        insight = build_category_insight(category, cat_df, cat_ex, score_df)
        playbook = CATEGORY_PLAYBOOK.get(category, {})
        brand = insight["brand"]
        product = insight["product"]
        platform = insight["platform"]
        best_format = insight["best_format"]
        best_days = int(insight["best_days"])
        route_name = playbook.get("route_name", "Consulting route")

        brief = (
            f"Create a {best_format} asset for {brand} focused on {product}. "
            f"This should not read like category wallpaper. Start from the category diagnosis, translate the problem in a way the buyer can immediately understand, and make the product's job legible early. "
            f"The point is to add interpretation value before the CTA asks for action. {best_format.title()} currently shows about {best_days} days of average survival in this segment, so the format has enough staying power to reward message discipline."
        )

        briefs.append({
            "priority": "P1",
            "segment": category,
            "brand": brand,
            "product": product,
            "platform": platform,
            "route_name": route_name,
            "title": f"[{brand}] {route_name} — {best_format.title()} on {platform}",
            "hook": insight["category_pattern"],
            "brief": brief,
            "why_this_now": insight["why_now"],
            "proof_stack": playbook.get("proof_stack", []),
            "opening_line": playbook.get("opening_line", ""),
            "cta": f"Ship one controlled hero asset on {platform}, then cut two derivative variants that change the opening lens but keep the core proof structure stable.",
            "do_not": playbook.get("do_not", "Do not collapse the strategy into generic category language."),
            "creative_map": [
                {"theme": insight["top_theme"], "saturation": "High", "action": "Do not lead here unless the proof or interpretation is materially sharper."},
                {"theme": get_second_theme(cat_ex), "saturation": "Medium", "action": "Use only as a supporting angle, not as the whole strategic spine."},
                {"theme": insight["gap_theme"], "saturation": "Low", "action": "Best lane to build distinctiveness next."},
            ],
            "category_pattern": insight["category_pattern"],
            "why_it_happens": insight["why_it_happens"],
            "strategic_implication": insight["strategic_implication"],
            "creative_direction": insight["creative_direction"],
            "execution_notes": insight["execution_notes"],
        })

    return briefs



def monday_actions(df: pd.DataFrame, ex: pd.DataFrame, score_df: pd.DataFrame, opp: float, misses: List[str]) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []

    for category in MOSAIC_PRODUCTS.keys():
        cat_df = df[df["category"] == category]
        cat_ex = ex[ex["category"] == category]
        if cat_df.empty:
            continue

        insight = build_category_insight(category, cat_df, cat_ex, score_df)
        brand = insight["brand"]
        product = insight["product"]
        platform = insight["platform"]

        if category == "Men's wellness":
            items.append({
                "priority": "P1",
                "title": f"{brand}: turn the next asset into a diagnosis moment",
                "copy": f"Use {product} on {platform} to test one mechanism-first opener and one testimonial-first opener. Keep the proof body unchanged so the team learns whether diagnosis or relatability wins attention first.",
            })
        elif category == "Women's wellness":
            items.append({
                "priority": "P1",
                "title": f"{brand}: organise the symptom story before selling the product",
                "copy": f"Brief one authority-led asset for {product} on {platform} that visually connects the symptom cluster before introducing the solution. The creative should remove confusion, not add more wellness language.",
            })
        else:
            items.append({
                "priority": "P1",
                "title": f"{brand}: make the parent smarter before asking for trust",
                "copy": f"Build one explainer-first asset for {product} on {platform}. If the parent learns something useful in frame one or two, the product will feel more credible by the time it appears.",
            })

    if not score_df.empty:
        leader = score_df.iloc[0]
        items.append({
            "priority": "P2",
            "title": f"Reverse-engineer {leader['brand']}",
            "copy": f"Pull the top 5 longest-running ads from {leader['brand']} and map hook type, proof device, and pacing. Brief the team on what to counter, not what to imitate.",
        })

    items.append({
        "priority": "P2",
        "title": "Delete repeated strategy language before publishing",
        "copy": "If a recommendation sentence can be copied from one category tab to another with only the brand name changed, rewrite it. A brief loses authority the moment it sounds mass-produced.",
    })

    if opp >= 20 and misses:
        items.append({
            "priority": "P3",
            "title": "Attack one under-owned lane deliberately",
            "copy": misses[0],
        })

    return items[:6]



def category_roasts(df: pd.DataFrame, ex: pd.DataFrame) -> Dict[str, str]:
    roasts: Dict[str, str] = {}

    for category in df["category"].dropna().unique():
        cat = ex[ex["category"] == category]
        cat_df = df[df["category"] == category]
        lead_theme = safe_mode(cat["theme"], "other / unclassified")
        lead_fmt = safe_mode(cat_df["format"], "unknown")
        mosaic_brand = MOSAIC_PRODUCTS.get(category, {}).get("brand", "Mosaic")

        if category == "Men's wellness":
            roasts[category] = (
                f"{lead_fmt.title()} heavy and still too reliant on '{lead_theme}'. {mosaic_brand} does not need to sound louder than the category; it needs to sound more exact."
            )
        elif category == "Women's wellness":
            roasts[category] = (
                f"Smooth on the surface, but too many ads are hiding behind '{lead_theme}'. {mosaic_brand} will win with explanation depth, not another polished generality."
            )
        else:
            roasts[category] = (
                f"Warm and trustworthy, but easy to blur together. '{lead_theme}' is doing too much category work, which leaves {mosaic_brand} room to differentiate through explanation."
            )

    return roasts



def build_executive_read(df: pd.DataFrame, ex: pd.DataFrame, score_df: pd.DataFrame, opp_score: float) -> str:
    if df.empty:
        return "No ads match the current dataset."

    top_format = (
        df[df["format"] != "unknown"]["format"].mode().iloc[0]
        if not df[df["format"] != "unknown"].empty else "creative"
    )
    top_theme = (
        ex[ex["theme"] != "other / unclassified"]["theme"].mode().iloc[0]
        if not ex[ex["theme"] != "other / unclassified"].empty else "other / unclassified"
    )
    leader = score_df.iloc[0]["brand"] if not score_df.empty else "the category leader"

    return (
        f"The market is active but increasingly compressed into familiar story shapes. {str(top_format).title()} is still the dominant container, '{top_theme}' is becoming the easiest repeatable script, and {leader} is currently converting consistency into visible control. "
        f"For Mosaic, the edge is unlikely to come from matching the category louder. It will come from sharper interpretation, cleaner proof logic, and faster occupation of message territory that still feels meaningfully under-owned. The current Opportunity Meter therefore sits at {opp_score}."
    )



def build_overview(df: pd.DataFrame, ex: pd.DataFrame, score_df: pd.DataFrame, opp_score: float) -> Dict[str, Any]:
    return {
        "total_ads": int(len(df)),
        "brands_tracked": int(df["brand"].nunique()),
        "categories_tracked": int(df["category"].nunique()),
        "avg_ad_age_days": round(float(df["ad_age_days"].mean()), 1),
        "top_format": (
            df[df["format"] != "unknown"]["format"].mode().iloc[0]
            if not df[df["format"] != "unknown"].empty else "unknown"
        ),
        "top_theme": (
            ex[ex["theme"] != "other / unclassified"]["theme"].mode().iloc[0]
            if not ex[ex["theme"] != "other / unclassified"].empty else "other / unclassified"
        ),
        "opportunity_meter": opp_score,
        "executive_read": build_executive_read(df, ex, score_df, opp_score),
    }



def build_awards(df: pd.DataFrame, score_df: pd.DataFrame) -> List[Dict[str, str]]:
    awards: List[Dict[str, str]] = []
    if score_df.empty:
        return awards

    leader = score_df.iloc[0]
    repetitive = score_df.sort_values("repetition", ascending=False).iloc[0]
    survivor = (
        df.groupby("brand")["ad_age_days"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
        .iloc[0]
    )

    awards = [
        {"label": "Most Aggressive Advertiser", "winner": leader["brand"], "why": f"War Score {leader['war_score']}"},
        {"label": "Most Repetitive Messaging", "winner": repetitive["brand"], "why": f"{repetitive['repetition']:.1f}% concentration"},
        {"label": "Best Survival Rate", "winner": survivor["brand"], "why": f"{survivor['ad_age_days']:.1f} avg live days"},
    ]
    return awards



def build_weekly_brief(overview: Dict[str, Any], creative: List[str], longevity: List[str], saturation: List[str], segment_insights: List[Dict[str, Any]], actions: List[Dict[str, str]]) -> str:
    lines: List[str] = ["Competitor Ad War Room — Weekly Brief", ""]
    lines.append("Executive Read")
    lines.append(overview["executive_read"])
    lines.append("")

    lines.append("What is changing in market behaviour")
    for i, line in enumerate(creative[:3], 1):
        lines.append(f"{i}. {line}")
    lines.append("")

    lines.append("What is surviving long enough to matter")
    for i, line in enumerate(longevity[:3], 1):
        lines.append(f"{i}. {line}")
    lines.append("")

    lines.append("Where the market is getting crowded")
    for i, line in enumerate(saturation[:3], 1):
        lines.append(f"{i}. {line}")
    lines.append("")

    lines.append("Category diagnosis")
    for insight in segment_insights:
        lines.append(f"- {insight['category']} | {insight['brand']} | {insight['product']}")
        lines.append(f"  Pattern: {insight['category_pattern']}")
        lines.append(f"  Implication: {insight['strategic_implication']}")
        lines.append(f"  Direction: {insight['creative_direction']}")
        lines.append("")

    lines.append("Actions for this week")
    for i, item in enumerate(actions[:4], 1):
        lines.append(f"{i}. {item['title']} — {item['copy']}")

    return "\n".join(lines)



def main() -> None:
    df = load_data()
    ex = explode_themes(df)
    score_df = compute_brand_scores(df)
    top_ads = compute_top_ads(df)

    opp_score, gaps, gap_records = opportunity_meter(df)
    creative = creative_trends(df, ex)
    longevity = longevity_signals(df, ex)
    shifts = format_shifts(df)
    saturation = message_saturation(ex)
    strategy = strategic_insights(df, ex, score_df)
    segment_insights = build_segment_insights(df, ex, score_df)
    roasts = category_roasts(df, ex)
    actions = monday_actions(df, ex, score_df, opp_score, gaps)
    briefs = generate_creative_briefs(df, ex, score_df, gaps)
    overview = build_overview(df, ex, score_df, opp_score)
    awards = build_awards(df, score_df)

    payload = {
        "overview": overview,
        "creative_trends": creative,
        "longevity_signals": longevity,
        "format_shifts": shifts,
        "message_saturation": saturation,
        "strategic_insights": strategy,
        "segment_insights": segment_insights,
        "gap_detection": gaps,
        "gap_records": gap_records,
        "category_roasts": roasts,
        "monday_actions": actions,
        "creative_briefs": briefs,
        "brand_scores": score_df.to_dict(orient="records"),
        "awards": awards,
    }

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    top_ads[
        [
            "brand",
            "category",
            "format",
            "primary_theme",
            "ad_age_days",
            "performance_proxy_score",
            "platform",
            "url",
            "ad_text",
        ]
    ].head(40).to_csv(OUTPUT_TOP_ADS, index=False)

    OUTPUT_BRIEF.write_text(
        build_weekly_brief(
            overview=overview,
            creative=creative,
            longevity=longevity,
            saturation=saturation,
            segment_insights=segment_insights,
            actions=actions,
        ),
        encoding="utf-8",
    )

    print(f"Saved -> {OUTPUT_JSON}")
    print(f"Saved -> {OUTPUT_TOP_ADS}")
    print(f"Saved -> {OUTPUT_BRIEF}")


if __name__ == "__main__":
    main()
