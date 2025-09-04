"""
rag_pipeline_multimodal.py

Hybrid retrieval (text + image) and answer generation using Flan-T5-small (CPU-friendly).
"""

import os
import json
from typing import List, Dict, Tuple
from pathlib import Path
from sentence_transformers import SentenceTransformer
import faiss
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, pipeline
from langchain_community.llms import HuggingFacePipeline
from dotenv import load_dotenv
import numpy as np
load_dotenv()

# Paths (must match outputs from embedding_multimodal.py)
PROCESSED_DIR = "data/processed"
FAISS_TEXT_INDEX = os.path.join(PROCESSED_DIR, "faiss_text.index")
FAISS_TEXT_META = os.path.join(PROCESSED_DIR, "faiss_text_meta.json")
FAISS_IMAGE_INDEX = os.path.join(PROCESSED_DIR, "faiss_image.index")
FAISS_IMAGE_META = os.path.join(PROCESSED_DIR, "faiss_image_meta.json")

# Models
TEXT_EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
IMAGE_EMBED_MODEL = "sentence-transformers/clip-ViT-B-32"
QA_MODEL_ID = "google/flan-t5-small"

# Retrieval & generation settings
TOP_K_TEXT = 3  # smaller number ensures context fits
TOP_K_IMAGE = 3
MAX_NEW_TOKENS = 256
MAX_INPUT_TOKENS = 512  # Flan-T5-small max input

# ----------------- FAISS and embedding utils -----------------

def load_faiss_index(index_path: str) -> faiss.Index:
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"{index_path} not found. Run embedding_multimodal.py first.")
    return faiss.read_index(index_path)

def load_meta(meta_path: str) -> List[Dict]:
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)

print("Loading embedding models...")
text_model = SentenceTransformer(TEXT_EMBED_MODEL)
image_model = SentenceTransformer(IMAGE_EMBED_MODEL)

print("Loading FAISS indexes and metadata...")
faiss_text = load_faiss_index(FAISS_TEXT_INDEX)
text_meta = load_meta(FAISS_TEXT_META)

faiss_image = None
image_meta = []
if os.path.exists(FAISS_IMAGE_INDEX):
    faiss_image = load_faiss_index(FAISS_IMAGE_INDEX)
    image_meta = load_meta(FAISS_IMAGE_META)
else:
    print("No image index found; image retrieval will be skipped.")

# ----------------- Encoding & Search -----------------

def encode_text_query(query: str) -> np.ndarray:
    emb = text_model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(emb)
    return emb

def encode_text_for_image_retrieval(query: str) -> np.ndarray:
    emb = image_model.encode([query], convert_to_numpy=True)
    faiss.normalize_L2(emb)
    return emb

def search_faiss(index: faiss.Index, query_emb: np.ndarray, top_k: int) -> Tuple[List[int], List[float]]:
    D, I = index.search(query_emb, top_k)
    if isinstance(D, np.ndarray) and isinstance(I, np.ndarray):
        distances, indices = D[0].tolist(), I[0].tolist()
    else:
        indices, distances = D[0].tolist(), I[0].tolist()
    return indices, distances

# ----------------- Retrieval functions -----------------

def get_top_text_hits(query: str, top_k=TOP_K_TEXT) -> List[Dict]:
    q_emb = encode_text_query(query)
    indices, scores = search_faiss(faiss_text, q_emb, top_k)
    hits = []
    for idx, score in zip(indices, scores):
        if idx < 0: continue
        meta = text_meta[idx]
        hits.append({"idx": idx, "score": float(score), "meta": meta})
    try:
        with open(os.path.join(PROCESSED_DIR, "chunks.json"), "r", encoding="utf-8") as f:
            chunks_data = json.load(f)
        for h in hits:
            h["text"] = chunks_data[h["idx"]]["text"]
    except Exception:
        for h in hits:
            h["text"] = h["meta"].get("snippet", "")
    return hits

def get_top_image_hits(query: str, top_k=TOP_K_IMAGE) -> List[Dict]:
    if faiss_image is None:
        return []
    q_emb = encode_text_for_image_retrieval(query)
    indices, scores = search_faiss(faiss_image, q_emb, top_k)
    hits = []
    for idx, score in zip(indices, scores):
        if idx < 0: continue
        meta = image_meta[idx]
        hits.append({"idx": idx, "score": float(score), "meta": meta})
    return hits

# ----------------- LLM setup -----------------

print("Loading QA model (Flan-T5-small)...")
tok = AutoTokenizer.from_pretrained(QA_MODEL_ID)
mdl = AutoModelForSeq2SeqLM.from_pretrained(QA_MODEL_ID)
gen = pipeline("text2text-generation", model=mdl, tokenizer=tok, max_new_tokens=MAX_NEW_TOKENS)
llm = HuggingFacePipeline(pipeline=gen)

# ----------------- Context truncation -----------------

def truncate_text(text, max_chars=300):
    return text[:max_chars] + ("..." if len(text) > max_chars else "")

def truncate_context_with_citations(text_hits, max_tokens=MAX_INPUT_TOKENS, tokenizer=tok):
    parts = []
    for idx, h in enumerate(text_hits, 1):
        text = truncate_text(h.get("text", ""))
        parts.append(f"[{idx}] {text}")
    context = "\n\n---\n\n".join(parts)
    tokens = tokenizer(context, return_tensors="pt")["input_ids"][0]
    if len(tokens) > max_tokens:
        tokens = tokens[:max_tokens]
    return tokenizer.decode(tokens, skip_special_tokens=True)

def answer_with_llm(text_hits: list, image_hits: list, question: str) -> str:
    context_text = truncate_context_with_citations(text_hits)
    if image_hits:
        image_parts = [f"[Image {idx+1}] See image file: {im['meta']['path']}" 
                       for idx, im in enumerate(image_hits)]
        context_text += "\n\n" + "\n\n".join(image_parts)
    prompt = (
        "You are a careful healthcare assistant specialized in women's health.\n"
        "Answer using ONLY the provided context. If the answer is not in the context, say you don't know.\n"
        "Cite sources using [number] references that map to the provided source list.\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        "Instructions:\n"
        "- Provide a concise, accurate answer (3–8 sentences).\n"
        "- Use neutral, evidence-based language.\n"
        "- Add citations like [1], [2] inline where relevant.\n"
    )
    return llm.invoke(prompt)

# ----------------- Pipeline -----------------

def query_pipeline(query: str, top_k_text=TOP_K_TEXT, top_k_image=TOP_K_IMAGE) -> Dict:
    text_hits = get_top_text_hits(query, top_k=top_k_text)
    image_hits = get_top_image_hits(query, top_k=top_k_image)
    answer = answer_with_llm(text_hits, image_hits, query)
    return {"query": query, "answer": answer, "text_hits": text_hits, "image_hits": image_hits}

# ----------------- Printing results -----------------

def print_results(res: Dict):
    print("\n" + "="*40)
    print("ANSWER")
    print("="*40 + "\n")
    print(res["answer"] + "\n")

    print("="*40)
    print("TOP TEXT HITS")
    print("="*40 + "\n")
    if res["text_hits"]:
        for i, h in enumerate(res["text_hits"], 1):
            src = h["meta"].get("source_file", h["meta"].get("source", "unknown"))
            page = h["meta"].get("page", "N/A")
            text_preview = h.get("text", "")[:500]
            print(f"[{i}] {src} (page {page}) | score={h['score']:.4f}")
            print(f"   {text_preview}...\n")
    else:
        print("No text hits found.\n")

    print("="*40)
    print("TOP IMAGE HITS")
    print("="*40 + "\n")
    if res["image_hits"]:
        for i, h in enumerate(res["image_hits"], 1):
            path = h["meta"]["path"]
            print(f"[{i}] {Path(path).name} | score={h['score']:.4f}")
            print(f"   Image path: {path}\n")
    else:
        print("No image hits found.\n")

# ----------------- Main -----------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Multimodal RAG (text + image) query")
    parser.add_argument("question", type=str, nargs="+", help="Your question")
    parser.add_argument("--k_text", type=int, default=TOP_K_TEXT)
    parser.add_argument("--k_image", type=int, default=TOP_K_IMAGE)
    args = parser.parse_args()

    query = " ".join(args.question)
    res = query_pipeline(query, top_k_text=args.k_text, top_k_image=args.k_image)
    print_results(res)
