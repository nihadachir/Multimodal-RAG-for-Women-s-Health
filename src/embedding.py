"""
embedding_multimodal.py (updated with captions)

Now:
 - extracts text embeddings
 - extracts image embeddings
 - generates captions with BLIP and stores them in metadata
"""

import os
import json
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
from transformers import BlipProcessor, BlipForConditionalGeneration

# Paths
IMAGES_DIR = "data/images"
PROCESSED_DIR = "data/processed"
CHUNKS_FILE = os.path.join(PROCESSED_DIR, "chunks.json")

# Outputs
FAISS_TEXT_INDEX = os.path.join(PROCESSED_DIR, "faiss_text.index")
FAISS_TEXT_META = os.path.join(PROCESSED_DIR, "faiss_text_meta.json")
FAISS_IMAGE_INDEX = os.path.join(PROCESSED_DIR, "faiss_image.index")
FAISS_IMAGE_META = os.path.join(PROCESSED_DIR, "faiss_image_meta.json")

os.makedirs(PROCESSED_DIR, exist_ok=True)


def build_and_save_faiss(embeddings: np.ndarray, meta_list: list, index_path: str, meta_path: str):
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, index_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_list, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(meta_list)} vectors to {index_path}")


def list_images(images_dir):
    return [str(p) for p in Path(images_dir).glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"}]


def generate_caption_blip(img: Image.Image, processor, model) -> str:
    inputs = processor(images=img, return_tensors="pt")
    out = model.generate(**inputs, max_new_tokens=30)
    return processor.decode(out[0], skip_special_tokens=True)


def main():
    # --- TEXT embeddings ---
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    texts = [c["text"] for c in chunks]
    text_metas = [c["metadata"] for c in chunks]

    text_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    text_emb = text_model.encode(texts, show_progress_bar=True, convert_to_numpy=True)

    build_and_save_faiss(text_emb, text_metas, FAISS_TEXT_INDEX, FAISS_TEXT_META)

    # --- IMAGE embeddings ---
    image_paths = list_images(IMAGES_DIR)
    if not image_paths:
        print("No images found in data/images/")
        return

    # Load models
    image_model = SentenceTransformer("sentence-transformers/clip-ViT-B-32")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

    images = []
    metas = []
    for p in tqdm(image_paths, desc="Processing images"):
        try:
            img = Image.open(p).convert("RGB")
            caption = generate_caption_blip(img, processor, blip_model)
            images.append(img)
            metas.append({"source_type": "image", "path": p, "caption": caption})
        except Exception as e:
            print(f"Skipping {p}: {e}")

    if not images:
        print("No valid images processed.")
        return

    image_emb = image_model.encode(images, show_progress_bar=True, convert_to_numpy=True)
    build_and_save_faiss(image_emb, metas, FAISS_IMAGE_INDEX, FAISS_IMAGE_META)


if __name__ == "__main__":
    main()
