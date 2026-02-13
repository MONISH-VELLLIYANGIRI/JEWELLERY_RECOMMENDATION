from typing import Dict, Any, List
from ..config import settings


class Ranker:
    """Deterministic, explainable ranking engine.

    FinalScore = w1*intent_match + w2*text_similarity + w3*occasion_score + w4*price_fit + w5*popularity
    We compute each component as a normalized 0..1 score and combine deterministically.
    """

    def __init__(self, weights: Dict[str, float] = None):
        self.weights = weights or settings.RANKING_WEIGHTS

    def score(self, intent: Dict[str, Any], candidate: Dict[str, Any]) -> Dict[str, Any]:
        # intent_match: overlap of category/material/style
        intent_match = self._intent_match(intent, candidate)
        
        # NEW: text similarity between query and product description
        text_similarity = self._text_similarity(intent, candidate)
        
        occasion_score = self._occasion_score(intent, candidate)
        price_fit = self._price_fit(intent, candidate)
        popularity = self._popularity(candidate)

        final = (
            self.weights.get("intent_match", 0.3) * intent_match
            + self.weights.get("text_similarity", 0.3) * text_similarity
            + self.weights.get("occasion_score", 0.1) * occasion_score
            + self.weights.get("price_fit", 0.2) * price_fit
            + self.weights.get("popularity", 0.1) * popularity
        )

        explanation = {
            "intent_match": intent_match,
            "text_similarity": text_similarity,
            "occasion_score": occasion_score,
            "price_fit": price_fit,
            "popularity": popularity,
            "final_score": final,
        }

        return {"score": final, "explanation": explanation}

    def _intent_match(self, intent, candidate):
        score = 0.0
        fields = ["category", "material", "style"]
        for f in fields:
            i_val = intent.get(f, {}).get("value") if isinstance(intent.get(f), dict) else intent.get(f)
            c_val = candidate.get(f) or candidate.get(f.lower())
            if i_val and c_val and str(i_val).lower() == str(c_val).lower():
                score += 1.0
        
        # Bonus for shape match
        shape_val = intent.get("shape", {}).get("value") if isinstance(intent.get("shape"), dict) else intent.get("shape")
        if shape_val:
            # Check if shape appears in candidate description or title
            desc = str(candidate.get("description", "")).lower()
            title = str(candidate.get("title", "")).lower()
            name = str(candidate.get("name", "")).lower()
            
            if shape_val.lower() in desc or shape_val.lower() in title or shape_val.lower() in name:
                score += 1.0
        
        return score / (len(fields) + 1)  # Normalize by number of fields including shape

    def _text_similarity(self, intent, candidate):
        """Calculate fuzzy text similarity between query keywords and product text."""
        keywords = intent.get("keywords", [])
        attributes = intent.get("attributes", [])
        
        if not keywords and not attributes:
            return 0.5  # Neutral score if no keywords
        
        # Combine all searchable text from candidate
        searchable_text = " ".join([
            str(candidate.get("description", "")),
            str(candidate.get("title", "")),
            str(candidate.get("name", "")),
            str(candidate.get("category", "")),
            str(candidate.get("material", "")),
            str(candidate.get("style", "")),
            str(candidate.get("occasion", "")),
        ]).lower()
        
        # Count keyword matches
        keyword_matches = sum(1 for kw in keywords if kw.lower() in searchable_text)
        attribute_matches = sum(1 for attr in attributes if attr.lower() in searchable_text)
        
        total_terms = len(keywords) + len(attributes)
        if total_terms == 0:
            return 0.5
        
        total_matches = keyword_matches + attribute_matches
        
        # Calculate match ratio with bonus for high match rates
        match_ratio = total_matches / total_terms
        
        # Apply sigmoid-like boost for high match rates
        if match_ratio > 0.7:
            return min(1.0, match_ratio * 1.2)
        
        return match_ratio

    def _occasion_score(self, intent, candidate):
        i_occ = intent.get("occasion", {}).get("value") if isinstance(intent.get("occasion"), dict) else intent.get("occasion")
        c_occ = candidate.get("occasion")
        if not i_occ:
            return 0.5
        return 1.0 if c_occ and str(i_occ).lower() == str(c_occ).lower() else 0.0

    def _price_fit(self, intent, candidate):
        pr = intent.get("price_range")
        price = candidate.get("price")
        if not pr or price is None:
            return 0.5
        mn, mx = pr.get("min", 0), pr.get("max", 10**9)
        if mn <= price <= mx:
            return 1.0
        # partial credit for near-range
        dist = 0
        if price < mn:
            dist = (mn - price) / (mn + 1)
        else:
            dist = (price - mx) / (mx + 1)
        return max(0.0, 1.0 - min(1.0, dist))

    def _popularity(self, candidate):
        # Use rating or views if available, else default
        pop = candidate.get("popularity") or candidate.get("rating") or candidate.get("views")
        try:
            val = float(pop)
            # normalize heuristically
            return min(1.0, val / (val + 10.0))
        except Exception:
            return 0.5
