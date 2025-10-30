# Multimodal RAG for Women's Health

This project is a **multimodal Retrieval-Augmented Generation (RAG)** pipeline specialized in women's health.  
It uses PDF documents and images (charts, figures) to answer questions with context-aware responses.

## Features

- Extract text chunks from PDFs
- Render pages or extract images
- Generate embeddings for text (MiniLM) and images (CLIP + BLIP captions)
- Query with a HuggingFace LLM for answers
- Include sources for transparency

## Setup

```bash
git clone https://github.com/nihadachir/Multimodal-RAG-for-Women-s-Health.git
cd Multimodal_RAG
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt

