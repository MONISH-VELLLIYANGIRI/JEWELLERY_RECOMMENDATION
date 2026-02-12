# Multimodal Jewelry Recommender (Backend)

This backend provides FastAPI endpoints for multimodal jewelry recommendations.

Key pieces:

- `config.py` — configuration and dataset paths
- `data_loader/loader.py` — loads and validates metadata CSV
- `vision_model/clip_model.py` — CLIP wrapper for image understanding
- `intent_classifier/intent_extractor.py` — extract structured intent from text
- `ranking_engine/ranker.py` — deterministic ranking engine
- `api_routes/recommend.py` — FastAPI endpoints

Setup:

1. Create a Python virtualenv and install `requirements.txt`.
2. Update `DATASET_PATH` in `config.py` or set environment variables.
3. Run the server:

```bash
uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```
