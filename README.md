# SchemeSaathi – AI Government Scheme Assistant

> **Understand Government Schemes in Your Language.**

SchemeSaathi is a simple, reliable AI-powered PDF question-answering app built with **Streamlit** and a custom **Naive RAG** pipeline (zero RAG frameworks, zero vector databases). Upload an official government scheme PDF and ask questions in **English**, **తెలుగు (Telugu)**, or **हिन्दी (Hindi)**.

All answers are strictly grounded in the uploaded PDF with page references.

---

## Features

- Upload one text-based official government scheme PDF (up to 20 MB)
- Page-by-page text extraction using **PyMuPDF** with graceful handling for corrupted, encrypted, empty, or scanned PDFs
- Custom Naive RAG pipeline in pure Python:
  1. Page-level text extraction
  2. ~500-word chunking with 50-word overlap and page numbers preserved
  3. Dense embeddings via `sentence-transformers` (`all-MiniLM-L6-v2`)
  4. Cosine similarity retrieval using **NumPy** (top 3 chunks with relevance threshold)
  5. Grounded answer generation via the **Google Gemini API** (`google-genai`)
  6. Source page citations and expandable source snippets
- Multilingual support: **English**, **తెలుగు (Telugu)**, and **हिन्दी (Hindi)**
- Multi-turn Q&A on the same PDF without re-uploading (cached in Streamlit session state)
- **Clear Document** button to reset the session

---

## Project Structure

```text
SchemeSaathi/
├── app.py              # Streamlit UI, upload validation, language selector, Q&A chat
├── rag.py              # Custom Naive RAG pipeline (extract, chunk, embed, search, generate)
├── requirements.txt    # Minimal Python dependencies
├── .env.example        # Environment variable template (no real API key)
├── .gitignore          # Excludes .env, secrets, venvs, and caches
└── README.md           # Documentation and deployment instructions
```

---

## Architecture (Custom Naive RAG)

```text
Uploaded PDF
   │
   ▼  PyMuPDF (rag.extract_text_from_pdf)
Page-wise Text + Page Numbers
   │
   ▼  Word-based Chunking (rag.chunk_text)
~500-word Chunks (50-word overlap, page number attached)
   │
   ▼  Sentence Transformers: all-MiniLM-L6-v2 (rag.generate_embeddings)
In-Memory NumPy Embeddings (stored in st.session_state)
   │
   ▼  User Question → Embedding → NumPy Cosine Similarity (top 3 chunks)
Relevant Document Chunks (filtered by similarity threshold)
   │
   ▼  Google Gemini API (rag.generate_answer)
Simple Grounded Answer in English / తెలుగు / हिन्दी + Source Pages
```

> **Note on multilingual retrieval:** `all-MiniLM-L6-v2` is trained primarily on English text. When you ask a question in Telugu or Hindi about an English PDF, `rag.py` uses Gemini to translate *only the search query* into English for embedding similarity lookup, while passing your original question and the retrieved excerpts to Gemini so the answer is returned in your selected language.

---

## Local Setup

### 1. Create and activate a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate      # On Windows: .venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure your Gemini API key

1. Get a free API key from [Google AI Studio](https://aistudio.google.com/).
2. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
3. Replace `your_gemini_api_key_here` in `.env` with your actual key:
   ```env
   GEMINI_API_KEY=your_actual_key
   ```
   *(Optional: set `GEMINI_MODEL` to override the default `gemini-3.5-flash-lite` model.)*

### 4. Run the application

```bash
streamlit run app.py
```

Open the local URL shown in the terminal (usually `http://localhost:8501`).

> The first time you upload a PDF, `all-MiniLM-L6-v2` (~90 MB) will be downloaded once and cached automatically.

---

## How to Test With Your Own PDF

Download an official, text-based (searchable) government scheme guideline PDF from an official government portal (for example, a ministry PDF from `india.gov.in` or a state portal), upload it in SchemeSaathi, and try:

- English: *"Who is eligible for this scheme?"*, *"What documents are required?"*, *"How can I apply?"*
- Telugu: *"ఈ పథకానికి ఎవరు అర్హులు?"*, *"దరఖాస్తు చేయడానికి ఏ పత్రాలు కావాలి?"*
- Hindi: *"इस योजना के लिए कौन पात्र है?"*, *"आवेदन के लिए कौन से दस्तावेज़ आवश्यक हैं?"*
- Unsupported question (e.g., *"What is the capital of France?"*): verify that the app replies that the information is not available in the uploaded document.
- Click **Clear Document** and confirm the document status and Q&A history reset.

---

## Deploying to Streamlit Community Cloud

### 1. Push your project to GitHub

Make sure `.env` is **not** committed (`.gitignore` already excludes it).

```bash
git init
git add .
git commit -m "Initial SchemeSaathi app"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repo-name>.git
git push -u origin main
```

### 2. Deploy on Streamlit Community Cloud

1. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
2. Click **Create app** (or **New app**).
3. Select your repository, branch (`main`), and main file path (`app.py`).
4. Open **Advanced settings** → **Secrets** and paste:
   ```toml
   GEMINI_API_KEY = "your_actual_gemini_api_key"
   ```
   *(Optional: add `GEMINI_MODEL = "gemini-3.5-flash-lite"` if you want to pin or change the model.)*
5. Click **Deploy!** and wait for packages to install.

### 3. Verify the live deployment

1. Confirm the app loads cleanly with no missing-key warnings.
2. Upload a real text-based official scheme PDF.
3. Ask questions in English, Telugu, and Hindi.
4. Check that source page numbers and expandable snippets appear.
5. Ask an unrelated question and confirm the honest "not available" response.
6. Test the **Clear Document** button.

---

## Limitations

- **No OCR support:** Scanned or image-only PDFs cannot be read; upload text-based (searchable) PDFs.
- **Single PDF at a time:** Uploading a new PDF replaces the previous one in the session.
- **Cross-lingual embeddings:** `all-MiniLM-L6-v2` works best on English text. Query translation handles Telugu/Hindi questions against English PDFs when a Gemini API key is configured, while fully Telugu/Hindi PDFs may yield lower similarity scores.
- **API rate limits & quotas:** Free-tier Gemini API keys have request limits.
- **Cold-start memory:** Downloading and loading `all-MiniLM-L6-v2` takes a few seconds on first run.

---

## Disclaimer

SchemeSaathi provides information extracted from uploaded documents for educational purposes. Always verify scheme details and eligibility with the relevant official government department.
