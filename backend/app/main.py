from fastapi import FastAPI
from .api_routes import recommend

app = FastAPI(title="Multimodal Jewelry Recommender")
app.include_router(recommend.router)


@app.get("/")
def root():
    return {"status": "ok", "service": "jewelry-recommender"}
