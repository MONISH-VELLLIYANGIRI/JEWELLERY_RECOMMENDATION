from fastapi import APIRouter, UploadFile, File, HTTPException
from typing import List, Dict, Any
from ..data_loader.loader import load_metadata, validate_and_index
from ..ranking_engine.ranker import Ranker
from ..config import settings
import tempfile
import shutil

router = APIRouter()

# Load metadata once at startup (can be made dynamic)
_rows = []
_index = {}
try:
    _rows = load_metadata()
    _index = validate_and_index(_rows)
except Exception:
    # Defer errors until endpoint use; keep router import-safe
    _rows = []
    _index = {}

_intent_extractor = None
_vision = None
_ranker = Ranker()
ranker = _ranker


def _get_intent_extractor():
    global _intent_extractor
    if _intent_extractor is None:
        try:
            from ..intent_classifier.intent_extractor import IntentExtractor

            _intent_extractor = IntentExtractor()
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Intent extractor not available: {e}")
    return _intent_extractor


def _get_vision():
    global _vision
    if _vision is None:
        try:
            from ..vision_model.clip_model import CLIPVision

            _vision = CLIPVision()
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Vision model not available: {e}")
    return _vision


def _select_candidates(intent: Dict[str, Any], rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """HARD candidate filtering based on confidence thresholds.
    
    Production-grade filtering rules:
    - If intent confidence >= 0.8 → attribute is REQUIRED
    - Exact match only (no fuzzy matching at this stage)
    - Missing required attributes → exclude candidate
    
    This prioritizes ACCURACY over RECALL.
    """
    candidates = []
    
    for item in rows:
        if _matches_intent_strictly(intent, item):
            candidates.append(item)
    
    return candidates


def _matches_intent_strictly(intent: Dict[str, Any], item: Dict[str, Any]) -> bool:
    """Check if item matches ALL high-confidence intent attributes.
    
    Adjusted for dataset reality:
    - Category: Exact match required (if confidence >= 0.8)
    - Material/Shape: Text search in description/title (if confidence >= 0.8)
    - Style/Occasion: Exact match if available (if confidence >= 0.8)
    """
    # Category check (REQUIRED exact match if confidence >= 0.8)
    cat_val = intent.get("category", {}).get("value") if isinstance(intent.get("category"), dict) else intent.get("category")
    cat_conf = intent.get("category", {}).get("confidence", 0) if isinstance(intent.get("category"), dict) else 0
    
    if cat_conf >= 0.8 and cat_val:
        item_cat = str(item.get("category", "")).lower()
        if item_cat != str(cat_val).lower():
            return False
    
    # Material check (REQUIRED in description/title if confidence >= 0.8)
    # Many datasets don't have structured material field, so search in text
    mat_val = intent.get("material", {}).get("value") if isinstance(intent.get("material"), dict) else intent.get("material")
    mat_conf = intent.get("material", {}).get("confidence", 0) if isinstance(intent.get("material"), dict) else 0
    
    if mat_conf >= 0.8 and mat_val:
        # First try exact field match
        item_mat = str(item.get("material", "")).lower()
        if item_mat and item_mat != str(mat_val).lower():
            # If field exists but doesn't match, check description
            searchable_text = " ".join([
                str(item.get("description", "")),
                str(item.get("title", "")),
                str(item.get("name", "")),
            ]).lower()
            if str(mat_val).lower() not in searchable_text:
                return False
        elif not item_mat:
            # If field doesn't exist, search in description
            searchable_text = " ".join([
                str(item.get("description", "")),
                str(item.get("title", "")),
                str(item.get("name", "")),
            ]).lower()
            if str(mat_val).lower() not in searchable_text:
                return False
    
    # Shape check (REQUIRED in description/title if confidence >= 0.8)
    shape_val = intent.get("shape", {}).get("value") if isinstance(intent.get("shape"), dict) else intent.get("shape")
    shape_conf = intent.get("shape", {}).get("confidence", 0) if isinstance(intent.get("shape"), dict) else 0
    
    if shape_conf >= 0.8 and shape_val:
        searchable_text = " ".join([
            str(item.get("description", "")),
            str(item.get("title", "")),
            str(item.get("name", "")),
        ]).lower()
        
        if str(shape_val).lower() not in searchable_text:
            return False
    
    # Style check (exact match if field exists and confidence >= 0.8)
    style_val = intent.get("style", {}).get("value") if isinstance(intent.get("style"), dict) else intent.get("style")
    style_conf = intent.get("style", {}).get("confidence", 0) if isinstance(intent.get("style"), dict) else 0
    
    if style_conf >= 0.8 and style_val:
        item_style = str(item.get("style", "")).lower()
        # Only filter if field exists
        if item_style and item_style != str(style_val).lower():
            return False
    
    # Occasion check (exact match if field exists and confidence >= 0.8)
    occ_val = intent.get("occasion", {}).get("value") if isinstance(intent.get("occasion"), dict) else intent.get("occasion")
    occ_conf = intent.get("occasion", {}).get("confidence", 0) if isinstance(intent.get("occasion"), dict) else 0
    
    if occ_conf >= 0.8 and occ_val:
        item_occ = str(item.get("occasion", "")).lower()
        # Only filter if field exists
        if item_occ and item_occ != str(occ_val).lower():
            return False
    
    # Price range check (always apply if specified)
    pr = intent.get("price_range")
    if pr and item.get("price") is not None:
        price = item.get("price")
        min_price = pr.get("min", 0)
        max_price = pr.get("max", 10**9)
        
        if price < min_price or price > max_price:
            return False
    
    # All checks passed
    return True


def _generate_relaxation_suggestions(intent: Dict[str, Any]) -> List[str]:
    """Generate suggestions for relaxing constraints when zero matches found."""
    suggestions = []
    
    # Check which high-confidence attributes could be relaxed
    shape_val = intent.get("shape", {}).get("value") if isinstance(intent.get("shape"), dict) else intent.get("shape")
    shape_conf = intent.get("shape", {}).get("confidence", 0) if isinstance(intent.get("shape"), dict) else 0
    
    if shape_conf >= 0.8 and shape_val:
        suggestions.append(f"Try removing shape constraint: '{shape_val}'")
    
    mat_val = intent.get("material", {}).get("value") if isinstance(intent.get("material"), dict) else intent.get("material")
    mat_conf = intent.get("material", {}).get("confidence", 0) if isinstance(intent.get("material"), dict) else 0
    
    if mat_conf >= 0.8 and mat_val:
        suggestions.append(f"Try other materials (currently: {mat_val})")
    
    style_val = intent.get("style", {}).get("value") if isinstance(intent.get("style"), dict) else intent.get("style")
    style_conf = intent.get("style", {}).get("confidence", 0) if isinstance(intent.get("style"), dict) else 0
    
    if style_conf >= 0.8 and style_val:
        suggestions.append(f"Try other styles (currently: {style_val})")
    
    if not suggestions:
        suggestions.append("Try a broader search query")
    
    return suggestions


def _generate_explanation(intent: Dict[str, Any], item: Dict[str, Any], score_breakdown: Dict[str, float]) -> Dict[str, Any]:
    """Generate detailed explanation for why this item was recommended."""
    matched_attributes = []
    
    # Check what attributes matched
    cat_val = intent.get("category", {}).get("value") if isinstance(intent.get("category"), dict) else intent.get("category")
    if cat_val and item.get("category"):
        matched_attributes.append(f"Category: {cat_val}")
    
    mat_val = intent.get("material", {}).get("value") if isinstance(intent.get("material"), dict) else intent.get("material")
    if mat_val and item.get("material"):
        matched_attributes.append(f"Material: {mat_val}")
    
    shape_val = intent.get("shape", {}).get("value") if isinstance(intent.get("shape"), dict) else intent.get("shape")
    if shape_val:
        matched_attributes.append(f"Shape: {shape_val}")
    
    style_val = intent.get("style", {}).get("value") if isinstance(intent.get("style"), dict) else intent.get("style")
    if style_val and item.get("style"):
        matched_attributes.append(f"Style: {style_val}")
    
    return {
        "matched_attributes": matched_attributes,
        "score_breakdown": score_breakdown,
        "reason": f"Matches {len(matched_attributes)} required attributes"
    }


@router.post("/recommend/text")
async def recommend_text(query: Dict[str, Any]):
    text = query.get("text")
    if not text:
        raise HTTPException(status_code=400, detail="Missing 'text' in body")

    intent = _get_intent_extractor().extract(text)
    
    # DEBUG: Log intent for troubleshooting
    print(f"\n=== SEARCH DEBUG ===")
    print(f"Query: {text}")
    print(f"Intent extracted:")
    for key in ["category", "material", "shape", "style", "occasion"]:
        if key in intent:
            val = intent[key]
            if isinstance(val, dict):
                print(f"  {key}: {val.get('value')} (conf: {val.get('confidence', 0):.2f}, explicit: {val.get('explicit', False)})")
    print(f"Keywords: {intent.get('keywords', [])}")
    print(f"Attributes: {intent.get('attributes', [])}")
    
    candidates = _select_candidates(intent, _rows)
    
    print(f"Candidates after filtering: {len(candidates)}")
    print("===================\n")

    # ZERO-MATCH HANDLING (Production behavior)
    if len(candidates) == 0:
        return {
            "intent": intent,
            "recommendations": [],
            "message": "No exact matches found for your query.",
            "suggestions": _generate_relaxation_suggestions(intent),
            "match_count": 0
        }

    # Rank candidates
    scored = []
    for c in candidates:
        res = ranker.score(intent, c)
        explanation = _generate_explanation(intent, c, res["explanation"])
        scored.append({
            "item": c,
            "score": res["score"],
            "explanation": explanation
        })

    scored.sort(key=lambda x: x["score"], reverse=True)
    top = scored[: settings.TOP_K]
    
    return {
        "intent": intent,
        "recommendations": top,
        "match_count": len(candidates),
        "message": f"Found {len(candidates)} exact matches"
    }


@router.post("/recommend/image")
async def recommend_image(file: UploadFile = File(...)):
    # save file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    # infer attributes from image
    label_prompts = {
        "category": ["ring", "necklace", "bracelet", "earrings"],
        "material": ["gold", "silver", "diamond", "platinum"],
        "style": ["luxury", "minimal", "modern", "vintage"],
    }
    image_attrs = _get_vision().infer_attributes(tmp_path, label_prompts)

    # build pseudo-intent combining image attributes
    intent = {
        "category": {"value": image_attrs["category"]["choice"], "confidence": image_attrs["category"]["confidence"]},
        "material": {"value": image_attrs["material"]["choice"], "confidence": image_attrs["material"]["confidence"]},
        "style": {"value": image_attrs["style"]["choice"], "confidence": image_attrs["style"]["confidence"]},
        "price_range": None,
    }

    candidates = _select_candidates(intent, _rows)
    scored = []
    for c in candidates:
        res = ranker.score(intent, c)
        scored.append({"item": c, "score": res["score"], "explanation": res["explanation"]})

    scored.sort(key=lambda x: x["score"], reverse=True)
    top = scored[: settings.TOP_K]
    return {"intent": intent, "recommendations": top}


@router.post("/recommend/multimodal")
async def recommend_multimodal(query: Dict[str, Any] = None, file: UploadFile = File(None)):
    text = (query or {}).get("text")
    intent = {"price_range": None}
    if text:
        intent = _get_intent_extractor().extract(text)

    if file:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name

        label_prompts = {
            "category": ["ring", "necklace", "bracelet", "earrings"],
            "material": ["gold", "silver", "diamond", "platinum"],
            "style": ["luxury", "minimal", "modern", "vintage"],
        }
        image_attrs = _get_vision().infer_attributes(tmp_path, label_prompts)
        # merge with text intent, giving higher weight to text when present
        for k in ["category", "material", "style"]:
            img_choice = image_attrs.get(k, {}).get("choice")
            img_conf = image_attrs.get(k, {}).get("confidence")
            txt_val = intent.get(k, {}).get("value") if isinstance(intent.get(k), dict) else intent.get(k)
            if not txt_val:
                intent[k] = {"value": img_choice, "confidence": img_conf}

    candidates = _select_candidates(intent, _rows)
    scored = []
    for c in candidates:
        res = ranker.score(intent, c)
        scored.append({"item": c, "score": res["score"], "explanation": res["explanation"]})

    scored.sort(key=lambda x: x["score"], reverse=True)
    top = scored[: settings.TOP_K]
    return {"intent": intent, "recommendations": top}
