from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from .api_routes import recommend
from .config import dataset_images_path

app = FastAPI(title="Multimodal Jewelry Recommender")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # React frontend
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve images statically
# This mounts the dataset images directory to /images
# e.g. http://localhost:8000/images/category/image.jpg
app.mount("/images", StaticFiles(directory=str(dataset_images_path())), name="images")

app.include_router(recommend.router)


@app.get("/")
def root():
    return {"status": "ok", "service": "jewelry-recommender"}
