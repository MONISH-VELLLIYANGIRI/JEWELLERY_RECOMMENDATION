from pathlib import Path
from PIL import Image
from typing import Dict, List
import torch
from transformers import CLIPProcessor, CLIPModel


class CLIPVision:
    """Lightweight CLIP wrapper used to extract image embeddings and
    run zero-shot attribute inference via text prompts.

    Note: This module uses CLIP for understanding (type, material, style).
    It does not perform retrieval by nearest-neighbor similarity for ranking.
    """

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)

    def image_embedding(self, image_path: str):
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            emb = self.model.get_image_features(**inputs)
        emb = emb.cpu().numpy()[0]
        return emb

    def infer_attributes(self, image_path: str, label_prompts: Dict[str, List[str]]) -> Dict[str, str]:
        """Infer attributes by scoring text prompts against the image.

        label_prompts: {"category": ["ring","necklace"], "material": [...], ...}
        Returns top choice for each field with normalized score.
        """
        image = Image.open(image_path).convert("RGB")
        inputs_image = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            image_emb = self.model.get_image_features(**inputs_image)

        results = {}
        for field, options in label_prompts.items():
            texts = [f"a photo of a {opt} jewelry" for opt in options]
            inputs_text = self.processor(text=texts, images=image, return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                logits_per_image = self.model(**inputs_text).logits_per_image
                probs = logits_per_image.softmax(dim=1).cpu().numpy()[0]

            best_idx = int(probs.argmax())
            results[field] = {"choice": options[best_idx], "confidence": float(probs[best_idx])}

        return results
