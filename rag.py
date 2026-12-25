"""Custom Naive RAG pipeline for SchemeSaathi.

Pipeline steps:
1. Extract text page by page from an uploaded PDF using PyMuPDF.
2. Split extracted text into overlapping ~500-word chunks with page numbers.
3. Generate embeddings for each chunk using Sentence Transformers (all-MiniLM-L6-v2).
4. Rank chunks for a user question using NumPy cosine similarity.
5. Generate a grounded answer using the Google Gemini API in the selected language.
"""

from __future__ import annotations

import os
import re
from typing import Any

import fitz  # PyMuPDF
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from sentence_transformers import SentenceTransformer

# Load environment variables from a local .env file when present.
load_dotenv()

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
CHUNK_SIZE_WORDS = 500
CHUNK_OVERLAP_WORDS = 50
TOP_K_CHUNKS = 3
MIN_SIMILARITY_THRESHOLD = 0.20

# Exact fallback message required when an answer is missing from the PDF.
NOT_FOUND_MESSAGE_EN = "This information is not available in the uploaded document."

LANGUAGE_CONFIG: dict[str, dict[str, str]] = {
    "English": {
        "instruction": "Respond in simple, clear, easy-to-understand English.",
        "not_found": NOT_FOUND_MESSAGE_EN,
    },
    "తెలుగు (Telugu)": {
        "instruction": (
            "Respond in natural, clear, easy-to-understand Telugu (తెలుగు script). "
            "Keep official scheme names, monetary amounts, dates, acronyms, and "
            "eligibility numbers accurate without changing their factual meaning."
        ),
        "not_found": (
            "ఈ సమాచారం అప్‌లోడ్ చేసిన పత్రంలో అందుబాటులో లేదు. "
            f"({NOT_FOUND_MESSAGE_EN})"
        ),
    },
    "हिन्दी (Hindi)": {
        "instruction": (
            "Respond in natural, clear, easy-to-understand Hindi (Devanagari script). "
            "Keep official scheme names, monetary amounts, dates, acronyms, and "
            "eligibility numbers accurate without changing their factual meaning."
        ),
        "not_found": (
            "यह जानकारी अपलोड किए गए दस्तावेज़ में उपलब्ध नहीं है। "
            f"({NOT_FOUND_MESSAGE_EN})"
        ),
    },
}


# ---------------------------------------------------------------------------
# Step 1: Text extraction
# ---------------------------------------------------------------------------
def extract_text_from_pdf(pdf_bytes: bytes) -> tuple[list[dict[str, Any]], int]:
    """Extract text page by page from PDF bytes using PyMuPDF.

    Returns:
        A tuple of (pages, total_pages), where each item in ``pages`` is
        ``{"page": <1-indexed page number>, "text": <cleaned page text>}``.

    Raises:
        ValueError: If the PDF is empty, corrupted, encrypted, or has no
            extractable text (for example, a scanned image-only PDF).
    """
    if not pdf_bytes:
        raise ValueError("The uploaded PDF file is empty.")

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError(
            "Could not open this file as a valid PDF. The file may be corrupted "
            "or not a real PDF document."
        ) from exc

    try:
        if doc.is_encrypted:
            raise ValueError(
                "This PDF is password-protected. Please upload an unlocked PDF."
            )

        total_pages = len(doc)
        if total_pages == 0:
            raise ValueError("The uploaded PDF contains no pages.")

        pages: list[dict[str, Any]] = []
        for page_index in range(total_pages):
            raw_text = doc.load_page(page_index).get_text("text") or ""
            cleaned_text = _clean_text(raw_text)
            if cleaned_text:
                pages.append({"page": page_index + 1, "text": cleaned_text})
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(
            "An error occurred while reading text from the PDF. "
            "Please try another file."
        ) from exc
    finally:
        doc.close()

    if not pages:
        raise ValueError(
            "No extractable text was found in this PDF. It appears to be a scanned "
            "or image-based PDF. SchemeSaathi does not support OCR — please upload "
            "a text-based (searchable) PDF."
        )

    return pages, total_pages


def _clean_text(text: str) -> str:
    """Collapse excessive whitespace while preserving readable paragraph breaks."""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Step 2: Text chunking
# ---------------------------------------------------------------------------
def chunk_text(
    pages: list[dict[str, Any]],
    chunk_size: int = CHUNK_SIZE_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
) -> list[dict[str, Any]]:
    """Split extracted page text into overlapping word-based chunks.

    Chunking is performed per page so every chunk maps cleanly to one exact
    source page number.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    chunks: list[dict[str, Any]] = []
    step = chunk_size - overlap
    chunk_id = 0

    for page_item in pages:
        page_num = page_item["page"]
        words = page_item["text"].split()
        if not words:
            continue

        start = 0
        while start < len(words):
            end = start + chunk_size
            chunk_words = words[start:end]
            chunk_str = " ".join(chunk_words).strip()
            if chunk_str:
                chunks.append(
                    {
                        "chunk_id": chunk_id,
                        "page": page_num,
                        "text": chunk_str,
                    }
                )
                chunk_id += 1

            if end >= len(words):
                break
            start += step

    return chunks


# ---------------------------------------------------------------------------
# Step 3: Embeddings
# ---------------------------------------------------------------------------
def load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load the Sentence Transformer model used for dense embeddings."""
    try:
        return SentenceTransformer(model_name)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load the embedding model '{model_name}'. "
            "Check your internet connection (required on first run to download "
            f"the model) and try again. Details: {exc}"
        ) from exc


def generate_embeddings(
    chunks: list[dict[str, Any]], model: SentenceTransformer
) -> np.ndarray:
    """Generate a 2D float32 NumPy array of embeddings for all text chunks."""
    if not chunks:
        return np.empty((0, 0), dtype=np.float32)

    texts = [chunk["text"] for chunk in chunks]
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return np.asarray(embeddings, dtype=np.float32)


# ---------------------------------------------------------------------------
# Step 4: Similarity search
# ---------------------------------------------------------------------------
def cosine_similarity_scores(
    query_embedding: np.ndarray, chunk_embeddings: np.ndarray
) -> np.ndarray:
    """Compute cosine similarity between one query vector and all chunk vectors."""
    if chunk_embeddings.size == 0:
        return np.array([], dtype=np.float32)

    query_vec = np.asarray(query_embedding, dtype=np.float32).reshape(-1)
    matrix = np.asarray(chunk_embeddings, dtype=np.float32)

    query_norm = np.linalg.norm(query_vec)
    chunk_norms = np.linalg.norm(matrix, axis=1)

    if query_norm == 0.0:
        return np.zeros(matrix.shape[0], dtype=np.float32)

    denom = np.where(chunk_norms == 0.0, 1e-10, chunk_norms) * query_norm
    scores = (matrix @ query_vec) / denom
    # Zero out any rows that originally had a zero norm.
    scores = np.where(chunk_norms == 0.0, 0.0, scores)
    return scores


def _contains_indic_script(text: str) -> bool:
    """Return True if text contains Telugu or Devanagari (Hindi) characters."""
    for ch in text:
        code = ord(ch)
        if (0x0C00 <= code <= 0x0C7F) or (0x0900 <= code <= 0x097F):
            return True
    return False


def _is_mostly_latin(text: str) -> bool:
    """Heuristic check for whether a document sample is predominantly Latin/English."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return True
    latin_count = sum(1 for ch in letters if ord(ch) < 128)
    return (latin_count / len(letters)) >= 0.70


def translate_query_for_search(
    question: str,
    api_key: str | None = None,
    model_name: str | None = None,
) -> str:
    """Translate a Telugu/Hindi query to English for better MiniLM retrieval.

    all-MiniLM-L6-v2 is primarily trained on English text. When a user asks a
    question in Telugu or Hindi against an English PDF, translating only the
    lookup query improves cosine similarity matching while the final answer is
    still generated from the user's original question.
    """
    if not api_key or not question.strip():
        return question

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=model_name or DEFAULT_GEMINI_MODEL,
            contents=(
                "Translate the following user question into a concise, accurate "
                "English search query. Output only the English translation with "
                "no quotes or explanation.\n\n"
                f"Question: {question}"
            ),
            config=types.GenerateContentConfig(temperature=0.0),
        )
        translated = (response.text or "").strip()
        return translated if translated else question
    except Exception:
        # Gracefully fall back to the original question if translation fails.
        return question


def retrieve_relevant_chunks(
    question: str,
    chunks: list[dict[str, Any]],
    chunk_embeddings: np.ndarray,
    model: SentenceTransformer,
    top_k: int = TOP_K_CHUNKS,
    min_similarity: float = MIN_SIMILARITY_THRESHOLD,
    api_key: str | None = None,
    model_name: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve up to ``top_k`` chunks whose cosine similarity meets the threshold."""
    clean_question = question.strip()
    if not clean_question or not chunks or chunk_embeddings.size == 0:
        return []

    search_query = clean_question
    sample_doc_text = " ".join(chunk["text"][:300] for chunk in chunks[:3])
    if _contains_indic_script(clean_question) and _is_mostly_latin(sample_doc_text):
        search_query = translate_query_for_search(
            clean_question, api_key=api_key, model_name=model_name
        )

    query_embedding = model.encode(
        [search_query], convert_to_numpy=True, show_progress_bar=False
    )[0]
    scores = cosine_similarity_scores(query_embedding, chunk_embeddings)

    # Sort indices from highest to lowest similarity.
    ranked_indices = np.argsort(scores)[::-1]

    results: list[dict[str, Any]] = []
    for idx in ranked_indices[:top_k]:
        score = float(scores[idx])
        if score < min_similarity:
            continue
        chunk = chunks[int(idx)]
        results.append(
            {
                "chunk_id": chunk["chunk_id"],
                "page": chunk["page"],
                "text": chunk["text"],
                "score": score,
            }
        )

    return results


# ---------------------------------------------------------------------------
# Step 5: Answer generation with Gemini
# ---------------------------------------------------------------------------
def get_env_api_key() -> str | None:
    """Return GEMINI_API_KEY from environment variables if configured."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    return key or None


def get_gemini_model_name(override: str | None = None) -> str:
    """Return the configured Gemini model name or the default Flash-Lite model."""
    if override and override.strip():
        return override.strip()
    env_model = os.getenv("GEMINI_MODEL", "").strip()
    return env_model or DEFAULT_GEMINI_MODEL


def build_prompt(
    question: str, retrieved_chunks: list[dict[str, Any]], language: str
) -> str:
    """Build a strictly grounded prompt combining retrieved chunks and language rules."""
    lang_info = LANGUAGE_CONFIG.get(language, LANGUAGE_CONFIG["English"])
    context_blocks = [
        f"[Page {chunk['page']}]\n{chunk['text']}" for chunk in retrieved_chunks
    ]
    context_text = "\n\n---\n\n".join(context_blocks)

    return (
        "You are SchemeSaathi, a helpful assistant that explains government schemes "
        "using ONLY the provided document excerpts.\n\n"
        "Strict Rules:\n"
        "1. Answer ONLY using facts explicitly stated in the Document Context below.\n"
        "2. Do NOT use outside knowledge, assumptions, or guesses.\n"
        "3. Never invent eligibility requirements, benefits, amounts, dates, "
        "deadlines, documents, or application procedures.\n"
        f"4. If the answer is not present in the Document Context, reply clearly with:\n"
        f'   "{lang_info["not_found"]}"\n'
        "5. Do not change the factual meaning when translating. Preserve exact scheme "
        "names, amounts, percentages, dates, and eligibility conditions.\n"
        f"6. Language requirement: {lang_info['instruction']}\n"
        "7. Keep the explanation simple, structured (bullet points when helpful), "
        "and beginner-friendly.\n\n"
        f"Document Context:\n{context_text}\n\n"
        f"User Question: {question}\n\n"
        "Answer:"
    )


def get_not_found_message(language: str) -> str:
    """Return the localized 'not available in document' message."""
    return LANGUAGE_CONFIG.get(language, LANGUAGE_CONFIG["English"])["not_found"]


def generate_answer(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
    language: str,
    api_key: str | None,
    model_name: str | None = None,
) -> str:
    """Generate a grounded answer from retrieved chunks via the Google Gemini API.

    Raises:
        ValueError: If the API key is missing.
        RuntimeError: If the Gemini API returns an error or rate limit response.
    """
    if not retrieved_chunks:
        return get_not_found_message(language)

    if not api_key or not api_key.strip():
        raise ValueError(
            "GEMINI_API_KEY is not configured. Add it to your local .env file or "
            "Streamlit Cloud Secrets before asking questions."
        )

    prompt = build_prompt(question.strip(), retrieved_chunks, language)
    selected_model = get_gemini_model_name(model_name)

    try:
        client = genai.Client(api_key=api_key.strip())
        response = client.models.generate_content(
            model=selected_model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.1),
        )
    except genai_errors.APIError as exc:
        status_code = getattr(exc, "code", None)
        if status_code == 429:
            raise RuntimeError(
                "Gemini API rate limit reached. Please wait a few seconds and try again."
            ) from exc
        if status_code in (401, 403):
            raise RuntimeError(
                "Gemini API authentication failed. Please verify your GEMINI_API_KEY."
            ) from exc
        raise RuntimeError(
            f"Gemini API error ({status_code or 'unknown'}). Please try again later."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            "Could not reach the Gemini API. Check your internet connection and try again."
        ) from exc

    answer_text = (response.text or "").strip()
    if not answer_text:
        return get_not_found_message(language)

    return answer_text
