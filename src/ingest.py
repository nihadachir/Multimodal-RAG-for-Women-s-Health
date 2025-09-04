import os
import json
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

# Paths
RAW_DATA_DIR = "data/raw_pdf"
PROCESSED_DIR = "data/processed"
OUTPUT_FILE = os.path.join(PROCESSED_DIR, "chunks.json")

# Ensure processed directory exists
os.makedirs(PROCESSED_DIR, exist_ok=True)

#PyPDF Loader is used to load PDF files into LangChain documents.(pdf+metadata)
#RecursiveCharacterTextSplitter is used to split documents into manageable chunks.
def load_pdfs(pdf_dir):
    """Load all PDFs from the directory into LangChain documents."""
    documents = []
    for file in os.listdir(pdf_dir):
        if file.endswith(".pdf"):
            pdf_path = os.path.join(pdf_dir, file)
            print(f" Loading {pdf_path} ...")
            loader = PyPDFLoader(pdf_path)
            docs = loader.load()
            for doc in docs:
                # Add metadata (filename, page number)
                doc.metadata["source_file"] = file
            documents.extend(docs)
    return documents

def split_documents(documents, chunk_size=1000, chunk_overlap=200):
    """Split documents into chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(documents)

def save_chunks(chunks, output_file):
    """Save processed chunks to JSON."""
    data = []
    for idx, chunk in enumerate(chunks):
        data.append({
            "id": idx,
            "text": chunk.page_content,
            "metadata": chunk.metadata
        })
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Saved {len(chunks)} chunks to {output_file}")

if __name__ == "__main__":
    # Step 1: Load PDFs
    docs = load_pdfs(RAW_DATA_DIR)
    print(f"Loaded {len(docs)} documents from PDFs")

    # Step 2: Split into chunks
    chunks = split_documents(docs)
    print(f" Split into {len(chunks)} chunks")

    # Step 3: Save chunks
    save_chunks(chunks, OUTPUT_FILE)
