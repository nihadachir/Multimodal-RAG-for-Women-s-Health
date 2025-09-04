"""
render_pdfs_to_images.py

Renders each page of PDFs in data/raw_pdfs/ into images in data/images/.


"""

import os
from pathlib import Path
from pdf2image import convert_from_path

RAW_PDF_DIR = "data/raw_pdf"
OUTPUT_DIR = "data/images"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def render_pdf(pdf_path, out_dir=OUTPUT_DIR):
    pdf_name = Path(pdf_path).stem
    pages = convert_from_path(pdf_path, dpi=200)  # adjust dpi for quality/size
    for i, page in enumerate(pages, start=1):
        img_filename = f"{pdf_name}_page{i}.png"
        img_path = os.path.join(out_dir, img_filename)
        page.save(img_path, "PNG")
    print(f"Rendered {len(pages)} pages from {pdf_path}")


def main():
    pdfs = list(Path(RAW_PDF_DIR).glob("*.pdf"))
    if not pdfs:
        print("No PDFs found in data/raw_pdf/")
        return
    for pdf in pdfs:
        render_pdf(pdf)


if __name__ == "__main__":
    main()
