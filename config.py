from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List
import yaml

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
COMPETITOR_FILE = BASE_DIR / "competitors.yaml"

MOSAIC_PORTFOLIO = {
    "Man Matters": "Men's wellness: hair, performance, skin, hygiene, and science-backed confidence.",
    "Be Bodywise": "Women's wellness: hair, skin, nutrition, body care, and hormonal-health language.",
    "Little Joys": "Kids wellness: parent-trust, emotional reassurance, and nutrition-led routines.",
    "Root Labs": "Ayurveda-led unisex wellness brand in Mosaic's portfolio.",
}

MOSAIC_PRODUCTS = {
    "Men's wellness": {
        "brand": "Man Matters",
        "products": ["DHT Blocker Kit", "Performance Gummies", "Sleep Gummies", "Beard Growth Kit", "Biotin Tablets"],
        "platforms": ["Instagram", "Facebook", "YouTube"],
    },
    "Women's wellness": {
        "brand": "Be Bodywise",
        "products": ["PCOS Balance Kit", "Hormone Balance Capsules", "Hair Fall Control Kit", "Glow Collagen", "Daily Probiotic"],
        "platforms": ["Instagram", "Facebook"],
    },
    "Baby care": {
        "brand": "Little Joys",
        "products": ["Baby Probiotic Drops", "Immunity Syrup", "DHA Gummies", "Sleep Support Drops"],
        "platforms": ["Facebook", "Instagram"],
    },
}

EXPECTED_THEMES_BY_CATEGORY = {
    "Men's wellness": [
        "hair loss", "testosterone", "doctor authority", "ugc testimonial",
        "discount / offer", "sleep / stress", "protein / nutrition",
        "weight management", "natural / ayurvedic", "ingredient-led",
    ],
    "Women's wellness": [
        "hormonal health", "acne treatment", "doctor authority", "emotional storytelling",
        "discount / offer", "skin glow / brightening", "gut health",
        "postpartum / new parent", "natural / ayurvedic", "weight management",
    ],
    "Baby care": [
        "parenting pain point", "doctor authority", "emotional storytelling",
        "ugc testimonial", "discount / offer", "protein / nutrition",
        "natural / ayurvedic", "product launch / new",
    ],
}

THEME_KEYWORDS = {
    # ── Core themes ──────────────────────────────────────────────────────
    "hair loss": [
        "hair loss", "hairfall", "hair fall", "bald", "balding",
        "thinning hair", "thinning", "regrow", "regrowth", "minoxidil", "alopecia", "dht",
    ],
    "hormonal health": [
        "pcos", "pcod", "period", "hormonal imbalance", "hormonal",
        "hormone", "menstrual cycle", "menstrual", "ovulation", "fertility", "bloating",
    ],
    "testosterone": [
        "testosterone", "low t", "stamina", "vitality", "energy levels",
        "men's health", "mens health", "male drive", "men's stamina",
    ],
    "acne treatment": [
        "acne", "pimple", "breakout", "blemish", "clear skin", "oil control", "blackhead", "spots",
    ],
    "doctor authority": [
        "doctor", "dermatologist", "gynaecologist", "gynecologist",
        "clinically proven", "science-backed", "lab tested",
        "expert recommended", "recommended by doctors", "trichologist",
        "mbbs", "clinical study", "expert",
    ],
    "ugc testimonial": [
        "my experience", "before and after", "transformation",
        "worked for me", "real results", "customer story",
        "user review", "verified buyer", "i tried", "testimonial", "review",
    ],
    "discount / offer": [
        "% off", "flat off", "discount", "sale", "limited time offer",
        "buy 1 get 1", "bogo", "coupon code", "deal of the day",
        "festive offer", "use code", "limited time", "deal", "offer",
    ],
    "parenting pain point": [
        "new mom", "newborn", "diaper rash", "sensitive baby skin",
        "fussy eater", "picky eater", "teething", "baby immunity",
        "colic", "baby", "toddler", "child nutrition", "fussy",
    ],
    "emotional storytelling": [
        "feel like yourself", "self-care routine", "feel seen", "you deserve",
        "motherhood journey", "confidence back", "feel beautiful", "glow inside out",
        "confidence", "journey", "motherhood", "self-care", "feel heard",
        "because you deserve",
    ],
    "sleep / stress": [
        "sleep better", "improve sleep", "stress relief", "fatigue",
        "rest and recover", "calm your mind", "anxiety relief", "melatonin",
        "sleep", "stress", "tired", "rest", "calm", "recovery", "anxiety",
    ],
    # ── New themes ────────────────────────────────────────────────────────
    "protein / nutrition": [
        "protein", "collagen", "vitamin d", "vitamin b12", "supplement",
        "omega 3", "calcium", "iron supplement", "biotin", "folic acid",
        "zinc", "multivitamin", "daily nutrition", "nutrition", "nutrient",
    ],
    "weight management": [
        "weight loss", "fat burn", "slim down", "lose weight",
        "metabolism boost", "body fat", "weight gain", "lean muscle", "weight management",
    ],
    "skin glow / brightening": [
        "glow", "skin brightening", "dark spots", "hyperpigmentation",
        "even skin tone", "radiant skin", "anti-aging", "wrinkle",
        "moisturize", "hydration", "niacinamide", "vitamin c serum", "serum",
    ],
    "gut health": [
        "gut health", "digestive health", "probiotic", "prebiotic",
        "bloated", "constipation", "digestion", "gut flora", "gut", "digestive",
    ],
    "natural / ayurvedic": [
        "ayurvedic", "herbal formula", "natural ingredients", "plant-based",
        "organic", "ashwagandha", "shatavari", "brahmi", "triphala",
        "no chemicals", "chemical-free", "ayurveda",
    ],
    "postpartum / new parent": [
        "postpartum", "after delivery", "new mother", "breastfeeding",
        "lactation", "nursing mom", "postnatal", "baby blues", "after pregnancy",
    ],
    "subscription / kit": [
        "monthly subscription", "starter kit", "trial pack", "combo pack",
        "wellness kit", "doctor-curated kit", "bundle", "kit", "subscription",
    ],
    "influencer / social proof": [
        "as seen on", "trending on instagram", "viral", "influencer approved",
        "featured in", "bestseller", "trending", "#haircare", "#skincare",
    ],
    "product launch / new": [
        "all new", "introducing", "now available", "just launched",
        "new formula", "upgraded", "version 2", "launching", "new launch",
    ],
    "ingredient-led": [
        "dht blocker", "keratin", "retinol", "hyaluronic acid", "ceramide",
        "peptide", "spf", "aha bha", "glycolic", "saw palmetto", "pumpkin seed",
        "minoxidil 5%", "niacinamide 10%", "active ingredient",
    ],
}

FORMAT_HINTS = {
    "video": ["video", "reel", "story_video", "motion", "shorts"],
    "carousel": ["carousel", "multi", "collection", "catalog"],
    "static image": ["image", "photo", "single image", "static"],
}


def load_competitors() -> List[Dict[str, Any]]:
    with COMPETITOR_FILE.open("r", encoding="utf-8") as f:
        payload = yaml.safe_load(f) or {}
    return payload.get("brands", [])
