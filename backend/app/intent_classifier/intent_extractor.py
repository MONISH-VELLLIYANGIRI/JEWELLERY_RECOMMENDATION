from typing import Dict, Any, List
from transformers import pipeline
import re


class IntentExtractor:
    """Extract structured intent fields from text using transformer zero-shot pipelines.

    Uses a multi-label/zero-shot approach to map free-form queries into structured
    fields the ranking engine expects. Enhanced with attribute and shape extraction.
    """

    def __init__(self):
        # We use zero-shot-classification for flexible field mapping
        self.zero_shot = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
        
        # Common shape/design keywords for jewelry
        self.shape_keywords = [
            "heart", "round", "oval", "square", "rectangular", "pear", 
            "marquise", "emerald", "cushion", "princess", "radiant",
            "asscher", "baguette", "trillion", "star", "flower", "leaf"
        ]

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

        # Extract shape/design attributes
        shape_info = self._extract_shape(text)
        
        # Extract keywords for fuzzy matching
        keywords = self._extract_keywords(text)
        
        # Extract descriptive attributes
        attributes = self._extract_attributes(text)

        # Budget extraction: simple numeric parse for currencies and ranges
        price_range = self._extract_price_range(text)
        
        # Determine which attributes are explicit (directly in query) vs inferred
        text_lower = text.lower()
        
        return {
            "raw_text": text,
            "keywords": keywords,
            "attributes": attributes,
            "shape": {
                "value": shape_info["value"], 
                "confidence": shape_info["confidence"],
                "explicit": shape_info["value"] is not None and str(shape_info["value"]).lower() in text_lower
            },
            "category": {
                "value": category, 
                "confidence": cat_conf,
                "explicit": category.lower() in text_lower
            },
            "material": {
                "value": material, 
                "confidence": mat_conf,
                "explicit": material.lower() in text_lower
            },
            "occasion": {
                "value": occasion, 
                "confidence": occ_conf,
                "explicit": occasion.lower() in text_lower
            },
            "style": {
                "value": style, 
                "confidence": sty_conf,
                "explicit": style.lower() in text_lower
            },
            "price_range": price_range,
        }

    def _extract_shape(self, text: str) -> Dict[str, Any]:
        """Extract shape/design information from text."""
        text_lower = text.lower()
        
        # Check for shape keywords
        detected_shapes = []
        for shape in self.shape_keywords:
            if shape in text_lower:
                detected_shapes.append(shape)
        
        if detected_shapes:
            # Use zero-shot to pick the most relevant shape if multiple found
            if len(detected_shapes) == 1:
                return {"value": detected_shapes[0], "confidence": 0.95}
            else:
                # Let zero-shot classifier pick the most relevant
                res = self.zero_shot(text, detected_shapes)
                return {"value": res["labels"][0], "confidence": float(res["scores"][0])}
        
        return {"value": None, "confidence": 0.0}

    def _extract_keywords(self, text: str) -> List[str]:
        """Extract meaningful keywords from query text."""
        # Remove common stop words and extract meaningful terms
        stop_words = {"a", "an", "the", "for", "with", "in", "on", "at", "to", "from", "of", "and", "or"}
        
        # Tokenize and clean
        words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
        keywords = [w for w in words if w not in stop_words and len(w) > 2]
        
        return keywords

    def _extract_attributes(self, text: str) -> List[str]:
        """Extract descriptive attributes from text."""
        text_lower = text.lower()
        attributes = []
        
        # Common jewelry attributes
        attribute_patterns = [
            "shaped", "cut", "design", "style", "pattern",
            "engraved", "embossed", "studded", "encrusted",
            "solitaire", "cluster", "halo", "pave", "channel",
            "twisted", "braided", "woven", "chain", "rope"
        ]
        
        for attr in attribute_patterns:
            if attr in text_lower:
                attributes.append(attr)
        
        # Also include detected shapes as attributes
        shape_info = self._extract_shape(text)
        if shape_info["value"]:
            attributes.append(shape_info["value"])
        
        return list(set(attributes))  # Remove duplicates

    def _extract_price_range(self, text: str):
        # lightweight heuristic: find numbers and dollar/rupee signs
        nums = re.findall(r"\$?\d+[\,\d]*", text)
        if not nums:
            return None
        # return simple min/max if multiple numbers found
        values = [int(re.sub(r"[^0-9]", "", n)) for n in nums]
        if len(values) == 1:
            val = values[0]
            return {"min": max(0, val - int(val * 0.2)), "max": int(val * 1.2)}
        return {"min": min(values), "max": max(values)}
