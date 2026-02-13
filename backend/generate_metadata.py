import csv
import random
from pathlib import Path
import os

# Dataset path
DATASET_PATH = Path("C:/Users/MONISH V/Downloads/archive (2)/Jewellery_Data")
METADATA_FILE = DATASET_PATH / "metadata.csv"

# Configuration for random generation
MATERIALS = ["Gold", "Silver", "Platinum", "Rose Gold", "White Gold"]
GEMSTONES = ["Diamond", "Ruby", "Sapphire", "Emerald", "Zircon", "Pearl"] # Added Pearl for necklaces
SHAPES = ["Round", "Oval", "Princess", "Heart", "Pear", "Marquise", "Cushion"]
STYLES = ["Modern", "Vintage", "Minimalist", "Luxury", "Boho", "Classic"]
OCCASIONS = ["Engagement", "Wedding", "Party", "Casual", "Anniversary"]

def generate_row(image_name, category):
    # Deterministic random based on filename to stay consistent if run multiple times
    # content-based randomization
    seed_val = sum(ord(c) for c in image_name)
    random.seed(seed_val)
    
    material = random.choice(MATERIALS)
    style = random.choice(STYLES)
    occasion = random.choice(OCCASIONS)
    
    # Logic to ensure we have specific test cases requested by user
    # "heart shaped diamond ring"
    # "gold necklace"
    
    is_heart_diamond = False
    is_gold_necklace = False
    
    if category == "ring":
        # Make ~10% satisfy "heart shaped diamond ring"
        if random.random() < 0.10: 
            shape = "Heart"
            gem = "Diamond"
            material = "White Gold" # or Platinum
            is_heart_diamond = True
        else:
            shape = random.choice(SHAPES)
            gem = random.choice(GEMSTONES) if random.random() > 0.3 else None # 30% plain metal
    else: # necklace
        shape = random.choice(SHAPES) if random.random() > 0.5 else None
        gem = random.choice(GEMSTONES) if random.random() > 0.5 else None
        
        # Make ~20% "gold necklace"
        if random.random() < 0.20:
            material = "Gold"
            is_gold_necklace = True

    # Construct Description and Title
    title_parts = []
    desc_parts = []
    
    if is_heart_diamond:
        title = "Heart Shaped Diamond Ring"
        desc = "Stunning heart shaped diamond ring set in white gold."
    elif is_gold_necklace:
        title = "Classic Gold Necklace"
        desc = "Elegant gold necklace perfect for any occasion."
    else:
        # Build generic
        if gem:
            title_parts.append(f"{gem}")
        
        if shape and category == "ring":
             title_parts.append(f"{shape} Cut")
        
        title_parts.append(f"{material} {category.capitalize()}")
        title = " ".join(title_parts)
        
        desc_parts.append(f"A beautiful {style.lower()} {category} made of {material}.")
        if gem:
             desc_parts.append(f"Features a radiant {gem}.")
        if shape:
             desc_parts.append(f"showcasing a {shape} shape design.")
             
        desc = " ".join(desc_parts)

    # Price generation
    if "Diamond" in title:
        price = random.randint(2000, 15000)
    elif "Gold" in material:
        price = random.randint(500, 3000)
    else:
        price = random.randint(100, 1000)

    return {
        "image": image_name,
        "category": category,
        "material": material,
        "price": price,
        "occasion": occasion,
        "style": style,
        "description": desc,
        "title": title,
        "shape": shape if shape else ""
    }

def main():
    if not DATASET_PATH.exists():
        print(f"Error: Dataset path not found: {DATASET_PATH}")
        return

    rows = []
    
    # Process Rings
    ring_dir = DATASET_PATH / "ring"
    if ring_dir.exists():
        for img in ring_dir.glob("*.jpg"):
            rows.append(generate_row(img.name, "ring"))
            
    # Process Necklaces
    neck_dir = DATASET_PATH / "necklace"
    if neck_dir.exists():
        for img in neck_dir.glob("*.jpg"):
            rows.append(generate_row(img.name, "necklace"))
    
    # Write CSV
    if rows:
        fieldnames = ["image", "category", "material", "price", "occasion", "style", "description", "title", "shape"]
        try:
            with open(METADATA_FILE, mode='w', newline='', encoding='utf-8') as csvfile:
                writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            print(f"Successfully generated metadata.csv with {len(rows)} products at {METADATA_FILE}")
        except PermissionError:
             print(f"Error: Permission denied writing to {METADATA_FILE}. Check file permissions.")
    else:
        print("No images found to generate metadata for.")

if __name__ == "__main__":
    main()
