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
    # Basic metadata filtering: category, material, price
    candidates = []
    for r in rows:
        # filter by category
        cat = intent.get("category", {}).get("value") if isinstance(intent.get("category"), dict) else intent.get("category")
        mat = intent.get("material", {}).get("value") if isinstance(intent.get("material"), dict) else intent.get("material")
        pr = intent.get("price_range")

        if cat and r.get("category") and str(r.get("category")).lower() != str(cat).lower():
            continue
        if mat and r.get("material") and str(r.get("material")).lower() != str(mat).lower():
            continue
        if pr and r.get("price") is not None:
            if r.get("price") < pr.get("min", 0) - 1000 or r.get("price") > pr.get("max", 10**9):
                # filter out very out-of-range items
                continue

        candidates.append(r)

    return candidates


@router.post("/recommend/text")
async def recommend_text(query: Dict[str, Any]):
    text = query.get("text")
    if not text:
        raise HTTPException(status_code=400, detail="Missing 'text' in body")

    intent = _get_intent_extractor().extract(text)
    candidates = _select_candidates(intent, _rows)

    scored = []
    for c in candidates:
        res = ranker.score(intent, c)
        scored.append({"item": c, "score": res["score"], "explanation": res["explanation"]})

    scored.sort(key=lambda x: x["score"], reverse=True)
    top = scored[: settings.TOP_K]
    return {"intent": intent, "recommendations": top}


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
