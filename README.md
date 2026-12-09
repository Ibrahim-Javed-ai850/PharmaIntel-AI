---
title: PharmaIntel AI
emoji: 🧬
colorFrom: teal
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
---

# PharmaIntel AI 🧬

**Ask questions about PDFs using OCR, semantic retrieval, and Claude.**

PharmaIntel AI is an educational end-to-end **retrieval-augmented generation (RAG)** application built from a Google Colab prototype. Upload a PDF, index its contents, and ask grounded questions with citations to source pages. It supports digital text PDFs and scanned pages through an OCR fallback.

> **Status:** Source code ready for review and deployment. This GitHub repository does not yet provide a live hosted demo. API credits are billed separately.

## Architecture

```mermaid
flowchart TD
    A[Upload PDF] --> B[PyMuPDF extraction]
    B --> C{Readable text?}
    C -- No --> D[OpenCV + Tesseract OCR]
    C -- Yes --> E[Clean and chunk text]
    D --> E
    E --> F[Sentence Transformers embeddings]
    F --> G[FAISS nearest-neighbor search]
    H[Question] --> I[Embed question]
    I --> G
    G --> J[Retrieve text and page labels]
    J --> K[Claude API: grounded answer]
    H --> K
    K --> L[Gradio chat]
```

## Features

- **PDF upload:** 15 MB and 35-page limits for an educational demo.
- **Hybrid extraction:** PyMuPDF text extraction with OpenCV preprocessing and Tesseract OCR fallback for scanned pages.
- **Chunking:** overlapping 200-word passages with 50-word overlap, retaining page references.
- **Semantic search:** `all-MiniLM-L6-v2` embeddings and FAISS L2 nearest-neighbor search.
- **Grounded generation:** Anthropic Claude Haiku receives retrieved excerpts and instructions to cite supporting pages.
- **Session isolation:** uploading a new PDF resets the old document index and conversation.
- **Secret-safe source code:** API credentials come from environment variables, not checked-in files.

## Quick start

Install Python 3.10+ and the **Tesseract OCR binary**, then:

```bash
git clone https://github.com/Ibrahim-Javed-ai850/PharmaIntel-AI.git
cd PharmaIntel-AI
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export ANTHROPIC_API_KEY="your_api_key_here"
python app.py
```

On Windows, activate with `.venv\Scripts\activate` and use PowerShell `$env:ANTHROPIC_API_KEY="..."`.

Install Tesseract on macOS with `brew install tesseract`; on Ubuntu with `sudo apt-get install tesseract-ocr`. Set `ANTHROPIC_API_KEY` privately on your computer or hosting platform; **never commit the real value**.

## Project structure

```text
PharmaIntel-AI/
├── app.py               # Gradio chat and Claude API calls
├── rag_pipeline.py      # Extraction, OCR, chunking, embeddings, FAISS
├── requirements.txt     # Python dependencies
├── packages.txt         # System dependency for OCR hosting
├── tests/
│   └── test_chunking.py # Core text processing smoke tests
├── .env.example         # Names of secrets (no credentials)
├── .gitignore           # Prevent accidental secret/document commits
└── README.md
```

## Run tests

```bash
python -m unittest discover -s tests
```

These are **basic** text-processing tests. Full end-to-end integration has not been validated in a deployed environment yet; it requires installing dependencies, testing real text and scanned PDFs, and an Anthropic account with credits.

## Deploy on Railway (Docker)

1. Import this GitHub repository into a new Railway project.
2. Railway will use the included `Dockerfile` and `railway.json`.
3. Under service **Variables**, set `ANTHROPIC_API_KEY` as a private environment variable. Optionally set `APP_USERNAME` and `APP_PASSWORD` together to require login (recommended for API cost control).
4. Generate a public domain in **Settings → Networking** and test a non-sensitive PDF.
5. Verify deployment logs; the app listens on Railway's `PORT`.

**Deployment has not yet been verified.** Remember that the API has usage costs and a public URL can consume your credits.

## Alternative: Hugging Face Spaces

1. Create a **Gradio Space** at [huggingface.co/new-space](https://huggingface.co/new-space).
2. Copy this repository's application and dependency files to the Space.
3. In the Space settings, configure `ANTHROPIC_API_KEY` as a **secret**, not a public variable.
4. For basic access protection, also set secret values `APP_USERNAME` and `APP_PASSWORD` (both required to enable login).
5. Verify the build logs and test with a **non-sensitive** sample document.

**Hosting is not yet configured.** A public demo can consume paid API credits. For a portfolio or interview, a password-protected demonstration is safer. Hosting uptime, prices and availability are determined by the hosting provider.

## Limitations and privacy

- Vector proximity does not guarantee that the retrieved excerpt actually answers a question.
- OCR can make mistakes on tables, low-resolution scans, and non-English documents.
- Generated answers can still be incorrect; verify cited pages. This is **not** clinical decision-support software.
- The uploaded PDF is indexed in the current browser session. When asking a question, selected passages are transmitted to Anthropic for answer generation. Do not upload confidential, proprietary, patient, or personal documents to a public demo.
- If an API key has appeared in a screenshot or saved notebook output, **revoke and replace it**. A `.gitignore` cannot remove a credential already leaked elsewhere.

## Built with

Python · PyMuPDF · OpenCV · Tesseract OCR · Sentence Transformers · FAISS · Anthropic Claude · Gradio

**Author:** Ibrahim Javed
