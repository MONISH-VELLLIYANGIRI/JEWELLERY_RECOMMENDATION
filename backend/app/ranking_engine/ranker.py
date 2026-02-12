from typing import Dict, Any, List
from ..config import settings


class Ranker:
    """Deterministic, explainable ranking engine.

    FinalScore = w1*intent_match + w2*occasion_score + w3*price_fit + w4*popularity
    We compute each component as a normalized 0..1 score and combine deterministically.
    """

    def __init__(self, weights: Dict[str, float] = None):
        self.weights = weights or settings.RANKING_WEIGHTS

    def score(self, intent: Dict[str, Any], candidate: Dict[str, Any]) -> Dict[str, Any]:
        # intent_match: overlap of category/material/style
        intent_match = self._intent_match(intent, candidate)
        occasion_score = self._occasion_score(intent, candidate)
        price_fit = self._price_fit(intent, candidate)
        popularity = self._popularity(candidate)

        final = (
            self.weights["intent_match"] * intent_match
            + self.weights["occasion_score"] * occasion_score
            + self.weights["price_fit"] * price_fit
            + self.weights["popularity"] * popularity
        )

        explanation = {
            "intent_match": intent_match,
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
        return score / len(fields)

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
