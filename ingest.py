import os
from pathlib import Path
import requests
from config import settings


def ingest_all_pdfs():
    pdf_dir = settings.UPLOAD_DIR
    pdf_files = [f for f in pdf_dir.iterdir() if f.suffix.lower() == ".pdf"]
    print(f"Found {len(pdf_files)} PDF(s): {[f.name for f in pdf_files]}")
    if not pdf_files:
        print("No PDF files found in uploads folder.")
        return
    files = [("files", (pdf.name, open(pdf, "rb"), "application/pdf")) for pdf in pdf_files]
    try:
        print("Sending POST request to /ingest endpoint...")
        response = requests.post("http://127.0.0.1:8000/ingest", files=files)
        print(f"Response status: {response.status_code}")
        print(f"Response: {response.text}")
    except Exception as e:
        print(f"Error during ingestion: {e}")
    finally:
        for _, f in files:
            f[1].close()

if __name__ == "__main__":
    ingest_all_pdfs()
    print("All PDFs ingested.")
