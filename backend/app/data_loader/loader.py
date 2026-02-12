import csv
from pathlib import Path
from typing import Dict, List, Any
from ..config import metadata_path, dataset_images_path


def load_metadata() -> List[Dict[str, Any]]:
    path = metadata_path()
    rows = []
    if path.exists():
        with open(path, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(r)
    else:
        # Fallback: if no metadata CSV, scan image folders and synthesize basic metadata
        img_root = dataset_images_path()
        if not img_root.exists():
            raise FileNotFoundError(f"Neither metadata file nor image folder found (expected images at {img_root})")

        for img_path in img_root.rglob("*.jpg"):
            rows.append({
                "image": img_path.name,
                "image_path": str(img_path),
                "category": img_path.parent.name,
                "material": None,
                "price": None,
                "occasion": None,
                "description": None,
            })

    # Basic validation and normalization
    for r in rows:
        # Ensure price is numeric
        p = r.get("price") or r.get("Price")
        try:
            r["price"] = float(p) if p is not None and p != "" else None
        except Exception:
            r["price"] = None

        # image path resolution: keep explicit path if present, else search for filename recursively
        explicit = r.get("image_path")
        if explicit:
            p = Path(explicit)
            if p.exists():
                r["image_path"] = str(p)
        else:
            img = r.get("image") or r.get("image_filename") or r.get("filename")
            found = None
            if img:
                root = dataset_images_path()
                for candidate in root.rglob(img):
                    found = candidate
                    break
            r["image_path"] = str(found) if found is not None else None

        # Add a web-friendly image URL that the frontend can request.
        # We expose images via the backend at /images/{category}/{filename}.
        try:
            if r.get("image") and r.get("category"):
                r["image_url"] = f"/images/{r.get('category')}/{r.get('image')}"
            elif r.get("image_path"):
                p = Path(r.get("image_path"))
                # category is parent folder name
                r["image_url"] = f"/images/{p.parent.name}/{p.name}"
            else:
                r["image_url"] = None
        except Exception:
            r["image_url"] = None

    return rows


def validate_and_index(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    # Build an index by id or filename
    index = {}
    for r in rows:
        key = r.get("id") or r.get("sku") or r.get("image") or r.get("image_path")
        if key:
            index[str(key)] = r
    return index
