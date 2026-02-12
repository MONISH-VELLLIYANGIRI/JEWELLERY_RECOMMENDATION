from typing import Dict, Any, List
from transformers import pipeline


class IntentExtractor:
    """Extract structured intent fields from text using transformer zero-shot pipelines.

    Uses a multi-label/zero-shot approach to map free-form queries into structured
    fields the ranking engine expects.
    """

    def __init__(self):
        # We use zero-shot-classification for flexible field mapping
        self.zero_shot = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")

    def extract(self, text: str) -> Dict[str, Any]:
        # Candidate labels for each structured field. In production, expand these lists.
        categories = ["ring", "necklace", "bracelet", "earrings"]
        materials = ["gold", "silver", "diamond", "platinum"]
        occasions = ["wedding", "engagement", "party", "casual", "formal"]
        styles = ["luxury", "minimal", "modern", "vintage"]

        def choose(label_set: List[str]):
            res = self.zero_shot(text, label_set)
            choice = res["labels"][0]
            confidence = float(res["scores"][0])
            return choice, confidence

        category, cat_conf = choose(categories)
        material, mat_conf = choose(materials)
        occasion, occ_conf = choose(occasions)
        style, sty_conf = choose(styles)

        # Budget extraction: simple numeric parse for currencies and ranges
        price_range = self._extract_price_range(text)

        return {
            "raw_text": text,
            "category": {"value": category, "confidence": cat_conf},
            "material": {"value": material, "confidence": mat_conf},
            "occasion": {"value": occasion, "confidence": occ_conf},
            "style": {"value": style, "confidence": sty_conf},
            "price_range": price_range,
        }

    def _extract_price_range(self, text: str):
        # lightweight heuristic: find numbers and dollar/rupee signs
        import re

        nums = re.findall(r"\$?\d+[\,\d]*", text)
        if not nums:
            return None
        # return simple min/max if multiple numbers found
        values = [int(re.sub(r"[^0-9]", "", n)) for n in nums]
        if len(values) == 1:
            val = values[0]
            return {"min": max(0, val - int(val * 0.2)), "max": int(val * 1.2)}
        return {"min": min(values), "max": max(values)}
