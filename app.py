"""Streamlit UI for SchemeSaathi – AI Government Scheme Assistant."""

from __future__ import annotations

import hashlib
import os

import streamlit as st

from rag import (
    EMBEDDING_MODEL_NAME,
    LANGUAGE_CONFIG,
    chunk_text,
    extract_text_from_pdf,
    generate_answer,
    generate_embeddings,
    get_env_api_key,
    get_gemini_model_name,
    load_embedding_model,
    retrieve_relevant_chunks,
)

MAX_FILE_SIZE_MB = 20
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
LANGUAGE_OPTIONS = list(LANGUAGE_CONFIG.keys())

LANGUAGE_DISPLAY_LABELS: dict[str, str] = {
    "English": "English",
    "తెలుగు (Telugu)": "తెలుగు",
    "हिन्दी (Hindi)": "हिन्दी",
}

UI_STRINGS: dict[str, dict[str, str]] = {
    "English": {
        "tagline": "Understand Government Schemes in Your Language.",
        "trust_pill": "Document-based AI Assistant",
        "language_label": "Answer language",
        "step_1": "Upload PDF",
        "step_2": "Ask",
        "step_3": "Sources",
        "hero_kicker": "Public Scheme Guide",
        "hero_title": "Government schemes made simple.",
        "hero_sub": (
            "Upload a government scheme document and ask questions in your preferred "
            "language. Get clear answers backed by the document."
        ),
        "feat_1_title": "Easy to Understand",
        "feat_1_desc": (
            "Turns dense scheme guidelines into simple, clear explanations anyone can follow."
        ),
        "feat_2_title": "Multilingual Support",
        "feat_2_desc": (
            "Ask questions and read answers in English, తెలుగు (Telugu), or हिन्दी (Hindi)."
        ),
        "feat_3_title": "Answers with Sources",
        "feat_3_desc": (
            "Inspect exact page numbers and supporting text from your uploaded document."
        ),
        "upload_title": "Upload Scheme Document",
        "upload_subtitle": "Choose a government scheme PDF from your device.",
        "chip_pdf": "PDF",
        "chip_max_size": "Max {mb} MB",
        "chip_text_based": "Text-based",
        "upload_note": "Every answer cites exact pages directly from your uploaded PDF.",
        "uploaded_success": "Uploaded successfully",
        "page_one": "{n} page",
        "page_many": "{n} pages",
        "pages_readable": "{readable} of {total} readable pages",
        "section_one": "{n} searchable section",
        "section_many": "{n} searchable sections",
        "replace_btn": "Replace",
        "replace_caption": "Upload a different PDF (max {mb} MB).",
        "replace_label": "Replace scheme PDF",
        "clear_doc_btn": "Clear Document",
        "chat_title": "Ask SchemeSaathi",
        "answering_in": "Answering in {lang}",
        "new_chat_btn": "New chat",
        "empty_chat_title": "Your document is ready to explore",
        "empty_chat_desc": (
            "Select a suggested question below or ask anything about eligibility, "
            "benefits, required documents, or how to apply."
        ),
        "suggestions_label": "Suggested questions",
        "user_label": "You",
        "sources_used": "Sources used · {pages}",
        "page_badge": "Page {p}",
        "similarity_label": "Similarity: {score:.2f}",
        "no_sources": "No matching document pages were found for this question.",
        "input_label": "Your question",
        "input_placeholder": "Ask anything about this scheme...",
        "send_btn": "Send",
        "composer_hint": (
            "Press Enter to send • Answers are strictly based on your uploaded PDF"
        ),
        "empty_question_warning": "Please type a question before clicking Send.",
        "upload_first_warning": "Please upload a PDF document first.",
        "missing_key_warning": (
            "Gemini API key not configured. You can upload and inspect a PDF, "
            "but please set `GEMINI_API_KEY` in `.env` (local) or Streamlit "
            "Secrets (cloud) to generate answers."
        ),
        "spinner_reading": "Reading your PDF and preparing it for questions...",
        "spinner_searching": "Finding relevant details in your document...",
        "err_invalid_type": "Invalid file type. Please choose a PDF document (.pdf).",
        "err_empty_file": "The selected file is empty. Please choose a valid PDF document.",
        "err_too_large": (
            "This file is too large ({size_mb:.1f} MB). "
            "Please upload a PDF smaller than {max_mb} MB."
        ),
        "err_no_text": "No readable text could be extracted from this PDF.",
        "err_generic_pdf": (
            "We could not process this PDF. Please make sure it is a valid, "
            "text-based PDF and try again."
        ),
        "err_generic_answer": (
            "An unexpected error occurred while generating the answer. Please try again."
        ),
        "disclaimer_prefix": "Disclaimer:",
        "disclaimer_text": (
            "Answers are generated using the uploaded document. "
            "Please verify important information with the official government source."
        ),
        "footer_text": "Built to make government schemes easier to understand.",
    },
    "తెలుగు (Telugu)": {
        "tagline": "ప్రభుత్వ పథకాలను మీ భాషలో అర్థం చేసుకోండి.",
        "trust_pill": "పత్ర ఆధారిత AI సహాయకుడు",
        "language_label": "భాషను ఎంచుకోండి",
        "step_1": "PDF అప్‌లోడ్",
        "step_2": "ప్రశ్న అడగండి",
        "step_3": "ఆధారాలు",
        "hero_kicker": "ప్రభుత్వ పథకాల మార్గదర్శి",
        "hero_title": "ప్రభుత్వ పథకాలు సులభంగా.",
        "hero_sub": (
            "ప్రభుత్వ పథకం పత్రాన్ని అప్‌లోడ్ చేసి, మీకు ఇష్టమైన భాషలో ప్రశ్నలు అడగండి. "
            "పత్రం ఆధారంగా స్పష్టమైన సమాధానాలను పొందండి."
        ),
        "feat_1_title": "సులభంగా అర్థమవుతుంది",
        "feat_1_desc": (
            "కఠినమైన పథకం నియమాలను ఎవరైనా సులభంగా అర్థం చేసుకునేలా వివరిస్తుంది."
        ),
        "feat_2_title": "బహుభాషా మద్దతు",
        "feat_2_desc": (
            "English, తెలుగు లేదా हिन्दी భాషల్లో ప్రశ్నలు అడిగి సమాధానాలు పొందండి."
        ),
        "feat_3_title": "ఆధారాలతో సమాధానాలు",
        "feat_3_desc": (
            "మీరు అప్‌లోడ్ చేసిన పత్రంలోని ఖచ్చితమైన పేజీ నంబర్లు మరియు సంబంధిత భాగాలను చూడండి."
        ),
        "upload_title": "పథకం పత్రాన్ని అప్‌లోడ్ చేయండి",
        "upload_subtitle": "మీ పరికరం నుండి ప్రభుత్వ పథకం PDF ఫైల్‌ను ఎంచుకోండి.",
        "chip_pdf": "PDF",
        "chip_max_size": "గరిష్టం {mb} MB",
        "chip_text_based": "టెక్స్ట్ ఆధారితం",
        "upload_note": (
            "ప్రతి సమాధానం మీరు అప్‌లోడ్ చేసిన PDF లోని ఖచ్చితమైన పేజీలను చూపిస్తుంది."
        ),
        "uploaded_success": "విజయవంతంగా అప్‌లోడ్ అయింది",
        "page_one": "{n} పేజీ",
        "page_many": "{n} పేజీలు",
        "pages_readable": "{total} లో {readable} చదవగల పేజీలు",
        "section_one": "{n} శోధించదగిన విభాగం",
        "section_many": "{n} శోధించదగిన విభాగాలు",
        "replace_btn": "మార్చండి",
        "replace_caption": "వేరే PDF ను అప్‌లోడ్ చేయండి (గరిష్టం {mb} MB).",
        "replace_label": "పథకం PDF ను మార్చండి",
        "clear_doc_btn": "పత్రాన్ని తొలగించండి",
        "chat_title": "SchemeSaathi ని అడగండి",
        "answering_in": "సమాధాన భాష: {lang}",
        "new_chat_btn": "కొత్త చాట్",
        "empty_chat_title": "మీ పత్రం ప్రశ్నలకు సిద్ధంగా ఉంది",
        "empty_chat_desc": (
            "క్రింది సూచించిన ప్రశ్నను ఎంచుకోండి లేదా అర్హత, ప్రయోజనాలు, "
            "అవసరమైన పత్రాలు లేదా దరఖాస్తు విధానం గురించి అడగండి."
        ),
        "suggestions_label": "సూచించిన ప్రశ్నలు",
        "user_label": "మీరు",
        "sources_used": "ఉపయోగించిన ఆధారాలు · {pages}",
        "page_badge": "పేజీ {p}",
        "similarity_label": "సామ్యం: {score:.2f}",
        "no_sources": "ఈ ప్రశ్నకు సరిపోయే పేజీలు పత్రంలో కనుగొనబడలేదు.",
        "input_label": "మీ ప్రశ్న",
        "input_placeholder": "ఈ పథకం గురించి ఏదైనా అడగండి...",
        "send_btn": "పంపండి",
        "composer_hint": (
            "పంపడానికి Enter నొక్కండి • సమాధానాలు మీరు అప్‌లోడ్ చేసిన PDF ఆధారంగా మాత్రమే ఇస్తాము"
        ),
        "empty_question_warning": "దయచేసి పంపే ముందు మీ ప్రశ్నను టైప్ చేయండి.",
        "upload_first_warning": "దయచేసి ముందుగా PDF పత్రాన్ని అప్‌లోడ్ చేయండి.",
        "missing_key_warning": (
            "Gemini API కీ సెట్ చేయబడలేదు. మీరు PDF ను అప్‌లోడ్ చేయవచ్చు, కానీ "
            "సమాధానాలు పొందడానికి `.env` (స్థానికంగా) లేదా Streamlit Secrets (క్లౌడ్) లో "
            "`GEMINI_API_KEY` ను జోడించండి."
        ),
        "spinner_reading": "మీ PDF ను చదువుతూ సిద్ధం చేస్తున్నాము...",
        "spinner_searching": "మీ పత్రంలో సంబంధిత వివరాలను వెతుకుతున్నాము...",
        "err_invalid_type": "చెల్లని ఫైల్ రకం. దయచేసి PDF పత్రాన్ని (.pdf) ఎంచుకోండి.",
        "err_empty_file": "ఎంచుకున్న ఫైల్ ఖాళీగా ఉంది. దయచేసి సరైన PDF ను ఎంచుకోండి.",
        "err_too_large": (
            "ఈ ఫైల్ చాలా పెద్దది ({size_mb:.1f} MB). "
            "దయచేసి {max_mb} MB కంటే తక్కువ ఉన్న PDF ను అప్‌లోడ్ చేయండి."
        ),
        "err_no_text": "ఈ PDF నుండి చదవగల టెక్స్ట్ ఏదీ సేకరించలేకపోయాము.",
        "err_generic_pdf": (
            "ఈ PDF ను ప్రాసెస్ చేయలేకపోయాము. ఇది సరైన, టెక్స్ట్ ఆధారిత PDF అని నిర్ధారించి మళ్లీ ప్రయత్నించండి."
        ),
        "err_generic_answer": (
            "సమాధానాన్ని రూపొందించడంలో ఊహించని లోపం జరిగింది. దయచేసి మళ్లీ ప్రయత్నించండి."
        ),
        "disclaimer_prefix": "గమనిక:",
        "disclaimer_text": (
            "సమాధానాలు అప్‌లోడ్ చేసిన పత్రం ఆధారంగా రూపొందించబడ్డాయి. "
            "ముఖ్యమైన వివరాలను సంబంధిత అధికారిక ప్రభుత్వ మూలంలో నిర్ధారించుకోండి."
        ),
        "footer_text": "ప్రభుత్వ పథకాలను సులభంగా అర్థం చేసుకునేందుకు రూపొందించబడింది.",
    },
    "हिन्दी (Hindi)": {
        "tagline": "सरकारी योजनाओं को अपनी भाषा में समझें।",
        "trust_pill": "दस्तावेज़ आधारित AI सहायक",
        "language_label": "भाषा चुनें",
        "step_1": "PDF अपलोड करें",
        "step_2": "प्रश्न पूछें",
        "step_3": "स्रोत देखें",
        "hero_kicker": "सरकारी योजना मार्गदर्शिका",
        "hero_title": "सरकारी योजनाएँ अब आसान।",
        "hero_sub": (
            "किसी सरकारी योजना का दस्तावेज़ अपलोड करें और अपनी पसंदीदा भाषा में प्रश्न पूछें। "
            "दस्तावेज़ पर आधारित स्पष्ट उत्तर प्राप्त करें।"
        ),
        "feat_1_title": "समझने में आसान",
        "feat_1_desc": (
            "जटिल योजना दिशानिर्देशों को सरल और स्पष्ट भाषा में समझाता है।"
        ),
        "feat_2_title": "बहुभाषी समर्थन",
        "feat_2_desc": (
            "English, తెలుగు या हिन्दी में प्रश्न पूछें और उत्तर पढ़ें।"
        ),
        "feat_3_title": "स्रोत के साथ उत्तर",
        "feat_3_desc": (
            "अपने अपलोड किए गए दस्तावेज़ के सटीक पेज नंबर और सहायक अंश देखें।"
        ),
        "upload_title": "योजना दस्तावेज़ अपलोड करें",
        "upload_subtitle": "अपने डिवाइस से सरकारी योजना की PDF फ़ाइल चुनें।",
        "chip_pdf": "PDF",
        "chip_max_size": "अधिकतम {mb} MB",
        "chip_text_based": "टेक्स्ट आधारित",
        "upload_note": (
            "हर उत्तर आपके अपलोड किए गए PDF के सटीक पेज नंबर दिखाता है।"
        ),
        "uploaded_success": "सफलतापूर्वक अपलोड किया गया",
        "page_one": "{n} पेज",
        "page_many": "{n} पेज",
        "pages_readable": "{total} में से {readable} पठनीय पेज",
        "section_one": "{n} खोजने योग्य अनुभाग",
        "section_many": "{n} खोजने योग्य अनुभाग",
        "replace_btn": "बदलें",
        "replace_caption": "दूसरी PDF अपलोड करें (अधिकतम {mb} MB)।",
        "replace_label": "योजना PDF बदलें",
        "clear_doc_btn": "दस्तावेज़ हटाएँ",
        "chat_title": "SchemeSaathi से पूछें",
        "answering_in": "उत्तर की भाषा: {lang}",
        "new_chat_btn": "नई चैट",
        "empty_chat_title": "आपका दस्तावेज़ तैयार है",
        "empty_chat_desc": (
            "नीचे दिए गए सुझाए गए प्रश्नों में से चुनें या पात्रता, लाभ, "
            "आवश्यक दस्तावेज़ या आवेदन प्रक्रिया के बारे में पूछें।"
        ),
        "suggestions_label": "सुझाए गए प्रश्न",
        "user_label": "आप",
        "sources_used": "उपयोग किए गए स्रोत · {pages}",
        "page_badge": "पेज {p}",
        "similarity_label": "समानता: {score:.2f}",
        "no_sources": "इस प्रश्न के लिए दस्तावेज़ में कोई मेल खाने वाला पेज नहीं मिला।",
        "input_label": "आपका प्रश्न",
        "input_placeholder": "इस योजना के बारे में कुछ भी पूछें...",
        "send_btn": "भेजें",
        "composer_hint": (
            "भेजने के लिए Enter दबाएँ • उत्तर केवल आपके अपलोड किए गए PDF पर आधारित हैं"
        ),
        "empty_question_warning": "कृपया भेजने से पहले अपना प्रश्न लिखें।",
        "upload_first_warning": "कृपया पहले एक PDF दस्तावेज़ अपलोड करें।",
        "missing_key_warning": (
            "Gemini API कुंजी सेट नहीं है। आप PDF अपलोड कर सकते हैं, लेकिन उत्तर "
            "बनाने के लिए `.env` (लोकल) या Streamlit Secrets (क्लाउड) में "
            "`GEMINI_API_KEY` जोड़ें।"
        ),
        "spinner_reading": "आपका PDF पढ़ा और तैयार किया जा रहा है...",
        "spinner_searching": "आपके दस्तावेज़ में प्रासंगिक जानकारी खोजी जा रही है...",
        "err_invalid_type": "अमान्य फ़ाइल प्रकार। कृपया एक PDF दस्तावेज़ (.pdf) चुनें।",
        "err_empty_file": "चुनी गई फ़ाइल खाली है। कृपया एक सही PDF दस्तावेज़ चुनें।",
        "err_too_large": (
            "यह फ़ाइल बहुत बड़ी है ({size_mb:.1f} MB)। "
            "कृपया {max_mb} MB से छोटी PDF अपलोड करें।"
        ),
        "err_no_text": "इस PDF से कोई पढ़ने योग्य टेक्स्ट नहीं निकाला जा सका।",
        "err_generic_pdf": (
            "हम इस PDF को प्रोसेस नहीं कर सके। कृपया सुनिश्चित करें कि यह एक सही, टेक्स्ट आधारित PDF है और फिर से प्रयास करें।"
        ),
        "err_generic_answer": (
            "उत्तर तैयार करते समय एक अप्रत्याशित त्रुटि हुई। कृपया पुनः प्रयास करें।"
        ),
        "disclaimer_prefix": "अस्वीकरण:",
        "disclaimer_text": (
            "उत्तर अपलोड किए गए दस्तावेज़ के आधार पर बनाए जाते हैं। "
            "कृपया महत्वपूर्ण जानकारी की पुष्टि आधिकारिक सरकारी स्रोत से करें।"
        ),
        "footer_text": "सरकारी योजनाओं को आसानी से समझने के लिए बनाया गया।",
    },
}


def get_ui(language: str) -> dict[str, str]:
    """Return localized UI text dictionary for the selected language."""
    return UI_STRINGS.get(language, UI_STRINGS["English"])

SUGGESTED_QUESTIONS: dict[str, list[str]] = {
    "English": [
        "What is this scheme about?",
        "Who is eligible?",
        "What benefits are provided?",
        "How can I apply?",
    ],
    "తెలుగు (Telugu)": [
        "ఈ పథకం దేని గురించి?",
        "ఈ పథకానికి ఎవరు అర్హులు?",
        "ఈ పథకం యొక్క ప్రయోజనాలు ఏమిటి?",
        "నేను ఎలా దరఖాస్తు చేసుకోవాలి?",
    ],
    "हिन्दी (Hindi)": [
        "यह योजना किस बारे में है?",
        "इस योजना के लिए कौन पात्र है?",
        "इस योजना के लाभ क्या हैं?",
        "मैं आवेदन कैसे कर सकता हूँ?",
    ],
}

# Crisp inline SVG icons (single-line strings prevent Markdown code-block parsing).
BRAND_ICON_SVG = (
    '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
    '<path d="M14 2H7a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V7l-5-5Z" stroke="#FFFFFF" stroke-width="1.8" stroke-linejoin="round"/>'
    '<path d="M14 2v5h5" stroke="#FFFFFF" stroke-width="1.8" stroke-linejoin="round"/>'
    '<path d="m9.2 14.5 1.9 1.9 3.8-4" stroke="#7CE6DC" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)

PDF_ICON_SVG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
    '<path d="M14 2H7a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V7l-5-5Z" stroke="#173B63" stroke-width="1.8" stroke-linejoin="round" fill="#EEF4FA"/>'
    '<path d="M14 2v5h5" stroke="#173B63" stroke-width="1.8" stroke-linejoin="round"/>'
    '<path d="M8.5 13h7M8.5 16.5h4.5" stroke="#168C85" stroke-width="1.8" stroke-linecap="round"/>'
    "</svg>"
)

PDF_SUCCESS_ICON_SVG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
    '<circle cx="12" cy="12" r="10" fill="#1A5E35"/>'
    '<path d="m8 12.3 2.6 2.6 5.4-5.4" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)

ASSISTANT_ICON_SVG = (
    '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
    '<path d="M14 2H7a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V7l-5-5Z" stroke="#FFFFFF" stroke-width="2" stroke-linejoin="round"/>'
    '<path d="m9.2 14.2 1.9 1.9 3.7-3.8" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)

FEATURE_ICON_SIMPLE = (
    '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
    '<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20" stroke="#173B63" stroke-width="1.8" stroke-linecap="round"/>'
    '<path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2Z" stroke="#173B63" stroke-width="1.8" stroke-linejoin="round"/>'
    '<path d="M9 8h6M9 12h4" stroke="#168C85" stroke-width="1.8" stroke-linecap="round"/>'
    "</svg>"
)

FEATURE_ICON_LANG = (
    '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
    '<circle cx="12" cy="12" r="9" stroke="#173B63" stroke-width="1.8"/>'
    '<path d="M3 12h18M12 3a14 14 0 0 1 0 18M12 3a14 14 0 0 0 0 18" stroke="#168C85" stroke-width="1.6"/>'
    "</svg>"
)

FEATURE_ICON_SOURCE = (
    '<svg width="19" height="19" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
    '<path d="M12 3 4 6.5V12c0 5 3.4 8.2 8 9 4.6-.8 8-4 8-9V6.5L12 3Z" stroke="#173B63" stroke-width="1.8" stroke-linejoin="round"/>'
    '<path d="m9 12 2 2 4-4" stroke="#168C85" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)

UPLOAD_SHIELD_SVG = (
    '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">'
    '<path d="M12 3 4 6.5V12c0 5 3.4 8.2 8 9 4.6-.8 8-4 8-9V6.5L12 3Z" stroke="#168C85" stroke-width="2" stroke-linejoin="round"/>'
    '<path d="m9 12 2 2 4-4" stroke="#168C85" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)


# ---------------------------------------------------------------------------
# Configuration helpers (Streamlit Cloud Secrets + local .env)
# ---------------------------------------------------------------------------
def get_api_key() -> str | None:
    """Read GEMINI_API_KEY from Streamlit secrets first, then environment variables."""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY")
        if secret_key and str(secret_key).strip():
            return str(secret_key).strip()
    except Exception:
        # No secrets.toml file in local development; fall back to .env.
        pass
    return get_env_api_key()


def get_model_override() -> str | None:
    """Read optional GEMINI_MODEL override from Streamlit secrets or env."""
    try:
        secret_model = st.secrets.get("GEMINI_MODEL")
        if secret_model and str(secret_model).strip():
            return str(secret_model).strip()
    except Exception:
        pass
    return os.getenv("GEMINI_MODEL")


@st.cache_resource(show_spinner=False)
def get_cached_embedding_model():
    """Cache the Sentence Transformer model so it loads only once."""
    return load_embedding_model(EMBEDDING_MODEL_NAME)


# ---------------------------------------------------------------------------
# Session state management
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    """Initialize required keys in Streamlit session state."""
    defaults = {
        "doc_hash": None,
        "doc_name": None,
        "doc_pages": 0,
        "doc_text_pages": 0,
        "chunks": [],
        "embeddings": None,
        "chat_history": [],
        "uploader_key": 0,
        "selected_language": "English",
        "upload_error": None,
        "pending_question": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def clear_document() -> None:
    """Reset the active document, embeddings, chat history, and uploader widget."""
    st.session_state.doc_hash = None
    st.session_state.doc_name = None
    st.session_state.doc_pages = 0
    st.session_state.doc_text_pages = 0
    st.session_state.chunks = []
    st.session_state.embeddings = None
    st.session_state.chat_history = []
    st.session_state.upload_error = None
    st.session_state.pending_question = None
    st.session_state.uploader_key += 1


def clear_chat_history() -> None:
    """Start a fresh conversation while keeping the uploaded document ready."""
    st.session_state.chat_history = []
    st.session_state.pending_question = None


def queue_suggested_question(question: str) -> None:
    """Store a clicked suggestion so it submits immediately on the next run."""
    st.session_state.pending_question = question


# ---------------------------------------------------------------------------
# HTML / formatting helpers
# ---------------------------------------------------------------------------
def _escape_html(text: str) -> str:
    """Escape HTML special characters before rendering dynamic text inside HTML."""
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _escape_html_multiline(text: str) -> str:
    """Escape HTML and convert newlines to <br> so Markdown never breaks HTML blocks."""
    return _escape_html(text).replace("\r\n", "\n").replace("\n", "<br>")


def _display_lang(lang_key: str) -> str:
    """Return short display label for a stored language key."""
    return LANGUAGE_DISPLAY_LABELS.get(lang_key, lang_key)


# ---------------------------------------------------------------------------
# Styling (Refined public-service design system)
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    """Apply cohesive, high-contrast, responsive public-service CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Noto+Sans+Devanagari:wght@400;500;600;700&family=Noto+Sans+Telugu:wght@400;500;600;700&display=swap');

        :root {
            --ss-navy: #173B63;
            --ss-navy-deep: #112C4A;
            --ss-navy-soft: #EEF3F8;
            --ss-teal: #168C85;
            --ss-teal-text: #0F6963;
            --ss-teal-soft: #E8F5F4;
            --ss-teal-border: #BDE2DE;
            --ss-bg: #F5F7FA;
            --ss-surface: #FFFFFF;
            --ss-surface-alt: #F8FAFC;
            --ss-text: #263238;
            --ss-muted: #526570;
            --ss-subtle: #647782;
            --ss-border: #D9E1E9;
            --ss-border-light: #E8EDF2;
            --ss-success-bg: #EDF7F1;
            --ss-success-border: #B8DFC6;
            --ss-success-text: #1A5E35;
            --ss-danger: #B42318;
            --ss-danger-soft: #FEF3F2;
            --ss-danger-border: #F5C2BE;
            --ss-shadow-sm: 0 1px 2px rgba(23, 59, 99, 0.04);
            --ss-shadow-md: 0 2px 6px rgba(23, 59, 99, 0.04), 0 8px 24px rgba(23, 59, 99, 0.05);
            --ss-radius: 14px;
            --ss-radius-sm: 10px;
        }

        /* Global canvas & font stack (explicit light-surface colors for dark-mode safety) */
        html, body, .stApp {
            font-family: "Inter", "Noto Sans Telugu", "Noto Sans Devanagari",
                         "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
            color: var(--ss-text);
            background-color: var(--ss-bg);
            -webkit-font-smoothing: antialiased;
        }
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            background-color: var(--ss-bg) !important;
            color: var(--ss-text) !important;
        }
        [data-testid="stHeader"] {
            background-color: transparent !important;
        }
        [data-testid="stToolbar"],
        [data-testid="stDecoration"],
        #MainMenu,
        footer {
            display: none !important;
        }
        .block-container,
        [data-testid="stMainBlockContainer"] {
            max-width: 940px;
            padding-top: 1.25rem !important;
            padding-bottom: 2.25rem !important;
            padding-left: 1.35rem !important;
            padding-right: 1.35rem !important;
        }

        /* Subtle consistent text defaults */
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li {
            color: var(--ss-text);
        }

        /* 1. Branded Header Bar */
        .ss-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.9rem;
            background: var(--ss-surface);
            border: 1px solid var(--ss-border);
            border-top: 3.5px solid var(--ss-navy);
            border-radius: var(--ss-radius);
            padding: 0.95rem 1.35rem;
            box-shadow: var(--ss-shadow-sm);
            margin-bottom: 0.95rem;
        }
        .ss-brand {
            display: flex;
            align-items: center;
            gap: 0.85rem;
        }
        .ss-logo-badge {
            width: 44px;
            height: 44px;
            min-width: 44px;
            border-radius: 11px;
            background-color: var(--ss-navy);
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 2px 6px rgba(23, 59, 99, 0.18);
        }
        .ss-title {
            font-size: 1.38rem;
            font-weight: 700;
            color: var(--ss-navy);
            line-height: 1.15;
            letter-spacing: -0.025em;
            margin: 0;
        }
        .ss-tagline {
            font-size: 0.88rem;
            color: var(--ss-muted);
            margin: 0.18rem 0 0 0;
            line-height: 1.35;
        }
        .ss-header-meta {
            display: flex;
            align-items: center;
            gap: 0.55rem;
            flex-wrap: wrap;
        }
        .ss-trust-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.42rem;
            padding: 0.34rem 0.78rem;
            border-radius: 999px;
            background-color: var(--ss-teal-soft);
            color: var(--ss-teal-text);
            border: 1px solid var(--ss-teal-border);
            font-size: 0.77rem;
            font-weight: 600;
            letter-spacing: 0.005em;
            white-space: nowrap;
        }
        .ss-trust-dot {
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background-color: var(--ss-teal);
        }

        /* 2. Utility Toolbar: Language + Live Workflow Stepper */
        .ss-lang-row {
            display: flex;
            align-items: center;
            gap: 0.55rem;
            margin-bottom: 0.25rem;
        }
        .ss-eyebrow {
            font-size: 0.74rem;
            font-weight: 700;
            color: var(--ss-subtle);
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin: 0;
        }
        .ss-stepper {
            display: flex;
            align-items: center;
            justify-content: flex-end;
            gap: 0.4rem;
            flex-wrap: wrap;
            min-height: 40px;
            padding-top: 0.15rem;
        }
        .ss-step {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-size: 0.78rem;
            font-weight: 600;
            color: var(--ss-subtle);
            padding: 0.24rem 0.6rem;
            border-radius: 999px;
            background-color: transparent;
            border: 1px solid transparent;
            white-space: nowrap;
        }
        .ss-step-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 18px;
            height: 18px;
            border-radius: 50%;
            font-size: 0.7rem;
            font-weight: 700;
            background-color: #E3E9F0;
            color: var(--ss-muted);
            font-variant-numeric: tabular-nums;
        }
        .ss-step--active {
            color: var(--ss-navy);
            background-color: var(--ss-surface);
            border-color: var(--ss-border);
            box-shadow: var(--ss-shadow-sm);
        }
        .ss-step--active .ss-step-num {
            background-color: var(--ss-navy);
            color: #FFFFFF;
        }
        .ss-step--done {
            color: var(--ss-teal-text);
        }
        .ss-step--done .ss-step-num {
            background-color: var(--ss-teal);
            color: #FFFFFF;
        }
        .ss-step-sep {
            color: #B4C0CC;
            font-size: 0.75rem;
            user-select: none;
        }

        /* Segmented Language Control */
        [data-testid="stSegmentedControl"] {
            gap: 0.3rem;
        }
        [data-testid="stSegmentedControl"] button {
            border-radius: 9px !important;
            border: 1px solid var(--ss-border) !important;
            background-color: var(--ss-surface) !important;
            color: var(--ss-text) !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            min-height: 38px !important;
            padding: 0.3rem 0.95rem !important;
            box-shadow: var(--ss-shadow-sm);
            transition: all 0.14s ease;
        }
        [data-testid="stSegmentedControl"] button:hover {
            border-color: var(--ss-teal) !important;
            color: var(--ss-navy) !important;
            background-color: #FAFDFD !important;
        }
        [data-testid="stSegmentedControl"] button[aria-checked="true"],
        [data-testid="stSegmentedControl"] button[kind="segmented_controlActive"] {
            background-color: var(--ss-navy) !important;
            border-color: var(--ss-navy) !important;
            color: #FFFFFF !important;
        }
        [data-testid="stSegmentedControl"] button[aria-checked="true"] p,
        [data-testid="stSegmentedControl"] button[kind="segmented_controlActive"] p {
            color: #FFFFFF !important;
        }

        /* 3. Welcome Hero & Feature Cards */
        .ss-hero {
            background: var(--ss-surface);
            border: 1px solid var(--ss-border);
            border-radius: var(--ss-radius);
            padding: 1.85rem 1.75rem 1.55rem 1.75rem;
            box-shadow: var(--ss-shadow-md);
            margin: 0.65rem 0 0.95rem 0;
            text-align: center;
        }
        .ss-hero-kicker {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: var(--ss-teal-text);
            background-color: var(--ss-teal-soft);
            border: 1px solid var(--ss-teal-border);
            padding: 0.22rem 0.68rem;
            border-radius: 999px;
            margin-bottom: 0.7rem;
        }
        .ss-hero h2 {
            font-size: 1.75rem;
            font-weight: 700;
            color: var(--ss-navy);
            letter-spacing: -0.025em;
            line-height: 1.2;
            margin: 0 0 0.55rem 0;
        }
        .ss-hero-sub {
            font-size: 0.98rem;
            color: var(--ss-muted);
            max-width: 580px;
            margin: 0 auto;
            line-height: 1.58;
        }
        .ss-features-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.85rem;
            margin-top: 1.45rem;
            text-align: left;
        }
        .ss-feature-card {
            background-color: var(--ss-surface-alt);
            border: 1px solid var(--ss-border-light);
            border-top: 2.5px solid var(--ss-teal);
            border-radius: 11px;
            padding: 1rem 1.05rem;
        }
        .ss-feature-icon {
            width: 36px;
            height: 36px;
            border-radius: 9px;
            background-color: var(--ss-surface);
            border: 1px solid var(--ss-border-light);
            display: flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 0.65rem;
        }
        .ss-feature-title {
            font-size: 0.93rem;
            font-weight: 700;
            color: var(--ss-navy);
            margin: 0 0 0.25rem 0;
        }
        .ss-feature-desc {
            font-size: 0.83rem;
            color: var(--ss-muted);
            margin: 0;
            line-height: 1.48;
        }

        /* Bordered Surface Cards */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--ss-surface) !important;
            border: 1px solid var(--ss-border) !important;
            border-radius: var(--ss-radius) !important;
            box-shadow: var(--ss-shadow-md) !important;
            padding: 1.15rem 1.3rem !important;
            margin-bottom: 0.65rem !important;
        }
        [data-testid="stVerticalBlockBorderWrapper"] > div {
            gap: 0.65rem !important;
        }

        /* 4. Upload Card & Dropzone */
        .ss-section-head {
            display: flex;
            align-items: flex-start;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 0.2rem;
        }
        .ss-section-title-row {
            display: flex;
            align-items: center;
            gap: 0.6rem;
        }
        .ss-icon-chip {
            width: 34px;
            height: 34px;
            min-width: 34px;
            border-radius: 9px;
            background-color: var(--ss-navy-soft);
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .ss-card-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: var(--ss-navy);
            letter-spacing: -0.015em;
            margin: 0;
            line-height: 1.25;
        }
        .ss-card-subtitle {
            font-size: 0.88rem;
            color: var(--ss-muted);
            margin: 0.1rem 0 0 0;
            line-height: 1.4;
        }
        .ss-spec-chips {
            display: flex;
            align-items: center;
            gap: 0.4rem;
            flex-wrap: wrap;
        }
        .ss-chip {
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            font-size: 0.74rem;
            font-weight: 600;
            color: var(--ss-muted);
            background-color: var(--ss-surface-alt);
            border: 1px solid var(--ss-border-light);
            border-radius: 6px;
            padding: 0.2rem 0.52rem;
            white-space: nowrap;
            font-variant-numeric: tabular-nums;
        }
        [data-testid="stFileUploader"] section {
            background-color: #F8FAFC !important;
            border: 1.5px dashed #AEBFD1 !important;
            border-radius: 11px !important;
            padding: 1.35rem 1.15rem !important;
            transition: border-color 0.15s ease, background-color 0.15s ease;
        }
        [data-testid="stFileUploader"] section:hover {
            border-color: var(--ss-teal) !important;
            background-color: #F1FAF9 !important;
        }
        [data-testid="stFileUploader"] section button {
            background-color: var(--ss-navy) !important;
            color: #FFFFFF !important;
            border: 1px solid var(--ss-navy) !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            font-size: 0.86rem !important;
            padding: 0.42rem 1rem !important;
        }
        [data-testid="stFileUploader"] section button:hover {
            background-color: var(--ss-navy-deep) !important;
            border-color: var(--ss-navy-deep) !important;
        }
        .ss-upload-note {
            display: flex;
            align-items: center;
            gap: 0.4rem;
            font-size: 0.8rem;
            color: var(--ss-subtle);
            margin-top: 0.2rem;
        }

        /* 5. Active Document Toolbar Card */
        .ss-doc-bar {
            display: flex;
            align-items: center;
            gap: 0.8rem;
            background-color: var(--ss-success-bg);
            border: 1px solid var(--ss-success-border);
            border-radius: 10px;
            padding: 0.68rem 0.9rem;
        }
        .ss-doc-info {
            min-width: 0;
            flex: 1;
        }
        .ss-doc-name {
            font-size: 0.93rem;
            font-weight: 700;
            color: #144A29;
            margin: 0;
            line-height: 1.3;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }
        .ss-doc-meta {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.35rem;
            font-size: 0.79rem;
            font-weight: 500;
            color: var(--ss-success-text);
            margin: 0.14rem 0 0 0;
            font-variant-numeric: tabular-nums;
        }
        .ss-doc-dot {
            color: #6BB386;
        }

        /* 6. Buttons & Popover */
        .stButton > button,
        [data-testid="stFormSubmitButton"] > button,
        [data-testid="stPopover"] > button {
            border-radius: 9px !important;
            min-height: 40px !important;
            font-weight: 600 !important;
            font-size: 0.87rem !important;
            box-shadow: var(--ss-shadow-sm);
            transition: all 0.14s ease;
        }
        .stButton > button[kind="primary"],
        [data-testid="stFormSubmitButton"] > button[kind="primary"] {
            background-color: var(--ss-navy) !important;
            border: 1px solid var(--ss-navy) !important;
            color: #FFFFFF !important;
        }
        .stButton > button[kind="primary"]:hover,
        [data-testid="stFormSubmitButton"] > button[kind="primary"]:hover {
            background-color: var(--ss-navy-deep) !important;
            border-color: var(--ss-navy-deep) !important;
        }
        .stButton > button[kind="primary"] p,
        [data-testid="stFormSubmitButton"] > button[kind="primary"] p {
            color: #FFFFFF !important;
        }
        .stButton > button[kind="secondary"],
        [data-testid="stPopover"] > button {
            background-color: var(--ss-surface) !important;
            border: 1px solid var(--ss-border) !important;
            color: var(--ss-navy) !important;
        }
        .stButton > button[kind="secondary"]:hover,
        [data-testid="stPopover"] > button:hover {
            border-color: var(--ss-teal) !important;
            background-color: #F3FAF9 !important;
            color: var(--ss-teal-text) !important;
        }
        .stButton > button:focus-visible,
        [data-testid="stFormSubmitButton"] > button:focus-visible,
        [data-testid="stPopover"] > button:focus-visible,
        [data-testid="stTextInput"] input:focus {
            outline: 2px solid var(--ss-teal) !important;
            outline-offset: 2px;
        }

        /* 7. Conversation Panel & Bubbles */
        .ss-chat-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
            padding-bottom: 0.65rem;
            border-bottom: 1px solid var(--ss-border-light);
            margin-bottom: 0.35rem;
        }
        .ss-lang-indicator {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            font-size: 0.76rem;
            font-weight: 600;
            color: var(--ss-teal-text);
            background-color: var(--ss-teal-soft);
            border: 1px solid var(--ss-teal-border);
            padding: 0.22rem 0.62rem;
            border-radius: 999px;
        }
        .ss-empty-chat {
            text-align: center;
            padding: 1.5rem 1.15rem 1.15rem 1.15rem;
            background-color: var(--ss-surface-alt);
            border: 1px dashed var(--ss-border);
            border-radius: 12px;
            margin: 0.25rem 0 0.75rem 0;
        }
        .ss-empty-icon {
            width: 40px;
            height: 40px;
            border-radius: 11px;
            background-color: var(--ss-navy-soft);
            display: inline-flex;
            align-items: center;
            justify-content: center;
            margin-bottom: 0.6rem;
        }
        .ss-empty-chat h4 {
            font-size: 1rem;
            font-weight: 700;
            color: var(--ss-navy);
            margin: 0 0 0.25rem 0;
        }
        .ss-empty-chat p {
            font-size: 0.88rem;
            color: var(--ss-muted);
            max-width: 480px;
            margin: 0 auto;
            line-height: 1.5;
        }
        .ss-suggestions-label {
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--ss-subtle);
            margin: 0.15rem 0 0.35rem 0;
        }

        /* User bubble (right aligned, deep navy) */
        .ss-chat-row-user {
            display: flex;
            justify-content: flex-end;
            margin: 0.85rem 0 0.5rem 0;
        }
        .ss-user-bubble {
            max-width: 80%;
            background-color: var(--ss-navy);
            color: #FFFFFF;
            padding: 0.78rem 1.05rem;
            border-radius: 14px 14px 4px 14px;
            font-size: 0.94rem;
            line-height: 1.52;
            box-shadow: 0 2px 6px rgba(23, 59, 99, 0.14);
            word-wrap: break-word;
        }
        .ss-user-meta {
            display: block;
            font-size: 0.71rem;
            font-weight: 600;
            color: #C4D6E8;
            letter-spacing: 0.02em;
            margin-bottom: 0.22rem;
        }

        /* Assistant bubble (clean white card, teal accent) */
        .ss-assistant-head {
            display: flex;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.35rem;
        }
        .ss-assistant-avatar {
            width: 24px;
            height: 24px;
            border-radius: 7px;
            background-color: var(--ss-teal);
            display: inline-flex;
            align-items: center;
            justify-content: center;
        }
        .ss-assistant-name {
            font-size: 0.8rem;
            font-weight: 700;
            color: var(--ss-navy);
        }
        .ss-msg-lang-chip {
            font-size: 0.7rem;
            font-weight: 600;
            color: var(--ss-subtle);
            background-color: var(--ss-surface-alt);
            border: 1px solid var(--ss-border-light);
            border-radius: 999px;
            padding: 0.08rem 0.48rem;
        }
        [data-testid="stChatMessage"] {
            background-color: var(--ss-surface-alt) !important;
            border: 1px solid var(--ss-border-light) !important;
            border-left: 3.5px solid var(--ss-teal) !important;
            border-radius: 4px 14px 14px 14px !important;
            padding: 0.9rem 1.1rem !important;
            margin: 0.15rem 0 0.75rem 0 !important;
        }
        [data-testid="stChatMessage"] [data-testid="stChatMessageAvatarAssistant"] {
            display: none !important;
        }
        [data-testid="stChatMessage"] p,
        [data-testid="stChatMessage"] li {
            font-size: 0.95rem;
            line-height: 1.62;
            color: var(--ss-text);
        }

        /* 8. Source References */
        [data-testid="stExpander"] {
            border: 1px solid var(--ss-border) !important;
            border-radius: 9px !important;
            background-color: var(--ss-surface) !important;
            margin-top: 0.55rem !important;
            box-shadow: var(--ss-shadow-sm);
        }
        [data-testid="stExpander"] summary {
            font-size: 0.83rem !important;
            font-weight: 600 !important;
            color: var(--ss-navy) !important;
            padding: 0.55rem 0.8rem !important;
        }
        [data-testid="stExpander"] summary:hover {
            color: var(--ss-teal-text) !important;
        }
        .ss-source-card {
            background-color: var(--ss-surface-alt);
            border: 1px solid var(--ss-border-light);
            border-left: 3px solid var(--ss-navy);
            border-radius: 7px;
            padding: 0.7rem 0.9rem;
            margin-bottom: 0.55rem;
        }
        .ss-source-card:last-child {
            margin-bottom: 0;
        }
        .ss-source-meta {
            display: flex;
            align-items: center;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 0.5rem;
            margin-bottom: 0.35rem;
        }
        .ss-page-badge {
            display: inline-flex;
            align-items: center;
            background-color: var(--ss-navy-soft);
            color: var(--ss-navy);
            font-size: 0.75rem;
            font-weight: 700;
            padding: 0.16rem 0.56rem;
            border-radius: 999px;
            font-variant-numeric: tabular-nums;
        }
        .ss-score-wrap {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            font-size: 0.74rem;
            font-weight: 600;
            color: var(--ss-muted);
            font-variant-numeric: tabular-nums;
        }
        .ss-score-bar {
            width: 56px;
            height: 5px;
            border-radius: 999px;
            background-color: #DDE5ED;
            overflow: hidden;
        }
        .ss-score-fill {
            height: 100%;
            border-radius: 999px;
            background-color: var(--ss-teal);
        }
        .ss-source-text {
            font-size: 0.85rem;
            color: #37474F;
            white-space: pre-wrap;
            line-height: 1.52;
            margin: 0;
        }

        /* 9. Composer Bar */
        .ss-composer-divider {
            border-top: 1px solid var(--ss-border-light);
            margin: 0.65rem 0 0.75rem 0;
        }
        [data-testid="stForm"] {
            border: none !important;
            padding: 0 !important;
            margin: 0 !important;
        }
        [data-testid="stTextInput"] input {
            border-radius: 10px !important;
            border: 1.2px solid #C5D1DE !important;
            background-color: var(--ss-surface) !important;
            color: var(--ss-text) !important;
            font-size: 0.95rem !important;
            min-height: 44px !important;
            padding: 0.55rem 0.9rem !important;
        }
        [data-testid="stTextInput"] input::placeholder {
            color: #788B96 !important;
        }
        [data-testid="stTextInput"] input:focus {
            border-color: var(--ss-teal) !important;
            box-shadow: 0 0 0 2px rgba(22, 140, 133, 0.14) !important;
        }
        .ss-composer-hint {
            font-size: 0.76rem;
            color: var(--ss-subtle);
            margin: 0.35rem 0 0 0.1rem;
        }

        /* Alerts polish */
        [data-testid="stAlert"] {
            border-radius: 10px !important;
            font-size: 0.88rem !important;
        }

        /* 10. Disclaimer & Footer */
        .ss-disclaimer {
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 0.5rem;
            margin-top: 1.25rem;
            padding: 0.72rem 1rem;
            border-radius: 10px;
            background-color: var(--ss-surface);
            border: 1px solid var(--ss-border-light);
            color: var(--ss-muted);
            font-size: 0.8rem;
            line-height: 1.45;
            text-align: center;
        }
        .ss-footer {
            margin-top: 0.55rem;
            text-align: center;
            font-size: 0.78rem;
            color: var(--ss-subtle);
            padding-bottom: 0.5rem;
        }

        /* Mobile & Tablet responsiveness */
        @media (max-width: 768px) {
            .block-container,
            [data-testid="stMainBlockContainer"] {
                padding-top: 0.85rem !important;
                padding-left: 0.8rem !important;
                padding-right: 0.8rem !important;
            }
            .ss-header {
                padding: 0.85rem 1rem;
            }
            .ss-title {
                font-size: 1.26rem;
            }
            .ss-stepper {
                justify-content: flex-start;
                min-height: auto;
                padding-top: 0.25rem;
            }
            .ss-hero {
                padding: 1.3rem 1.05rem 1.15rem 1.05rem;
            }
            .ss-hero h2 {
                font-size: 1.38rem;
            }
            .ss-features-grid {
                grid-template-columns: 1fr;
                gap: 0.65rem;
            }
            [data-testid="stVerticalBlockBorderWrapper"] {
                padding: 0.95rem 0.95rem !important;
            }
            .ss-user-bubble {
                max-width: 92%;
            }
            [data-testid="stSegmentedControl"] button {
                padding: 0.3rem 0.72rem !important;
                font-size: 0.85rem !important;
            }
            .ss-disclaimer {
                flex-direction: column;
                gap: 0.25rem;
            }
            /* Stack columns gracefully on small screens */
            [data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
                gap: 0.45rem !important;
            }
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
                flex: 1 1 100% !important;
                min-width: 100% !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# UI sections
# ---------------------------------------------------------------------------
def render_header(ui: dict[str, str]) -> None:
    """Render the compact SchemeSaathi header bar."""
    st.markdown(
        f"""
        <header class="ss-header">
            <div class="ss-brand">
                <div class="ss-logo-badge">{BRAND_ICON_SVG}</div>
                <div>
                    <h1 class="ss-title">SchemeSaathi</h1>
                    <p class="ss-tagline">{_escape_html(ui["tagline"])}</p>
                </div>
            </div>
            <div class="ss-header-meta">
                <div class="ss-trust-pill">
                    <span class="ss-trust-dot"></span>
                    {_escape_html(ui["trust_pill"])}
                </div>
            </div>
        </header>
        """,
        unsafe_allow_html=True,
    )


def render_utility_bar() -> tuple[str, dict[str, str]]:
    """Render the language selector paired with a live 3-step workflow indicator."""
    has_doc = bool(st.session_state.chunks)
    has_chat = bool(st.session_state.chat_history)

    # Read language selection early so the utility bar labels match the active language.
    current_lang = st.session_state.selected_language
    if current_lang not in LANGUAGE_OPTIONS:
        current_lang = "English"
    ui = get_ui(current_lang)

    col_lang, col_steps = st.columns([1.15, 1], vertical_alignment="center")
    with col_lang:
        lang_label_slot = st.empty()
        selection = st.segmented_control(
            ui["language_label"],
            options=LANGUAGE_OPTIONS,
            default=current_lang,
            format_func=_display_lang,
            selection_mode="single",
            label_visibility="collapsed",
            key="language_segmented_control",
        )
        # Guard against clicking the active option returning None.
        if selection is None:
            selection = current_lang
        st.session_state.selected_language = selection
        ui = get_ui(selection)
        lang_label_slot.markdown(
            f'<div class="ss-lang-row"><p class="ss-eyebrow">{_escape_html(ui["language_label"])}</p></div>',
            unsafe_allow_html=True,
        )

    with col_steps:
        s1_cls = "ss-step--done" if has_doc else "ss-step--active"
        s2_cls = (
            "ss-step--done"
            if has_chat
            else ("ss-step--active" if has_doc else "")
        )
        s3_cls = "ss-step--active" if has_chat else ""
        st.markdown(
            f"""
            <div class="ss-stepper" aria-label="Workflow steps">
                <span class="ss-step {s1_cls}">
                    <span class="ss-step-num">1</span> {_escape_html(ui["step_1"])}
                </span>
                <span class="ss-step-sep">&rsaquo;</span>
                <span class="ss-step {s2_cls}">
                    <span class="ss-step-num">2</span> {_escape_html(ui["step_2"])}
                </span>
                <span class="ss-step-sep">&rsaquo;</span>
                <span class="ss-step {s3_cls}">
                    <span class="ss-step-num">3</span> {_escape_html(ui["step_3"])}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selection, ui


def render_welcome_section(ui: dict[str, str]) -> None:
    """Render the refined welcome hero and three feature cards before upload."""
    st.markdown(
        f"""
        <section class="ss-hero">
            <span class="ss-hero-kicker">{_escape_html(ui["hero_kicker"])}</span>
            <h2>{_escape_html(ui["hero_title"])}</h2>
            <p class="ss-hero-sub">{_escape_html(ui["hero_sub"])}</p>
            <div class="ss-features-grid">
                <div class="ss-feature-card">
                    <div class="ss-feature-icon">{FEATURE_ICON_SIMPLE}</div>
                    <p class="ss-feature-title">{_escape_html(ui["feat_1_title"])}</p>
                    <p class="ss-feature-desc">{_escape_html(ui["feat_1_desc"])}</p>
                </div>
                <div class="ss-feature-card">
                    <div class="ss-feature-icon">{FEATURE_ICON_LANG}</div>
                    <p class="ss-feature-title">{_escape_html(ui["feat_2_title"])}</p>
                    <p class="ss-feature-desc">{_escape_html(ui["feat_2_desc"])}</p>
                </div>
                <div class="ss-feature-card">
                    <div class="ss-feature-icon">{FEATURE_ICON_SOURCE}</div>
                    <p class="ss-feature-title">{_escape_html(ui["feat_3_title"])}</p>
                    <p class="ss-feature-desc">{_escape_html(ui["feat_3_desc"])}</p>
                </div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_upload_card(ui: dict[str, str]) -> None:
    """Render the prominent PDF upload card before a document is uploaded."""
    with st.container(border=True):
        st.markdown(
            f"""
            <div class="ss-section-head">
                <div class="ss-section-title-row">
                    <div class="ss-icon-chip">{PDF_ICON_SVG}</div>
                    <div>
                        <h3 class="ss-card-title">{_escape_html(ui["upload_title"])}</h3>
                        <p class="ss-card-subtitle">{_escape_html(ui["upload_subtitle"])}</p>
                    </div>
                </div>
                <div class="ss-spec-chips">
                    <span class="ss-chip">{_escape_html(ui["chip_pdf"])}</span>
                    <span class="ss-chip">{_escape_html(ui["chip_max_size"].format(mb=MAX_FILE_SIZE_MB))}</span>
                    <span class="ss-chip">{_escape_html(ui["chip_text_based"])}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        uploaded_file = st.file_uploader(
            ui["upload_subtitle"],
            type=["pdf"],
            accept_multiple_files=False,
            key=f"pdf_uploader_{st.session_state.uploader_key}",
            label_visibility="collapsed",
        )

        st.markdown(
            f"""
            <div class="ss-upload-note">
                {UPLOAD_SHIELD_SVG}
                <span>{_escape_html(ui["upload_note"])}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if uploaded_file is not None:
            process_uploaded_pdf(uploaded_file, ui)
        else:
            st.session_state.upload_error = None

        if st.session_state.upload_error:
            st.error(st.session_state.upload_error)


def render_active_document_card(ui: dict[str, str]) -> None:
    """Render a compact document toolbar with Replace popover and Clear button."""
    safe_name = _escape_html(st.session_state.doc_name or "document.pdf")
    total_pages = st.session_state.doc_pages
    text_pages = st.session_state.doc_text_pages
    chunk_count = len(st.session_state.chunks)

    if total_pages == text_pages:
        pages_text = (
            ui["page_one"].format(n=total_pages)
            if total_pages == 1
            else ui["page_many"].format(n=total_pages)
        )
    else:
        pages_text = ui["pages_readable"].format(readable=text_pages, total=total_pages)

    sections_text = (
        ui["section_one"].format(n=chunk_count)
        if chunk_count == 1
        else ui["section_many"].format(n=chunk_count)
    )

    with st.container(border=True):
        col_info, col_replace, col_clear = st.columns(
            [4.0, 1.05, 1.35], vertical_alignment="center"
        )
        with col_info:
            st.markdown(
                f"""
                <div class="ss-doc-bar">
                    {PDF_SUCCESS_ICON_SVG}
                    <div class="ss-doc-info">
                        <p class="ss-doc-name" title="{safe_name}">{safe_name}</p>
                        <p class="ss-doc-meta">
                            <span>{_escape_html(ui["uploaded_success"])}</span>
                            <span class="ss-doc-dot">&bull;</span>
                            <span>{_escape_html(pages_text)}</span>
                            <span class="ss-doc-dot">&bull;</span>
                            <span>{_escape_html(sections_text)}</span>
                        </p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with col_replace:
            with st.popover(ui["replace_btn"], use_container_width=True):
                st.caption(ui["replace_caption"].format(mb=MAX_FILE_SIZE_MB))
                replacement = st.file_uploader(
                    ui["replace_label"],
                    type=["pdf"],
                    accept_multiple_files=False,
                    key=f"pdf_uploader_{st.session_state.uploader_key}",
                    label_visibility="collapsed",
                )
                if replacement is not None:
                    process_uploaded_pdf(replacement, ui)
                else:
                    st.session_state.upload_error = None
        with col_clear:
            st.button(
                ui["clear_doc_btn"],
                on_click=clear_document,
                use_container_width=True,
                type="secondary",
            )

        if st.session_state.upload_error:
            st.error(st.session_state.upload_error)


def render_source_references(item: dict, ui: dict[str, str]) -> None:
    """Render expandable source page references with visual relevance bars."""
    pages = item.get("pages") or []
    sources = item.get("sources") or []

    if not pages or not sources:
        st.caption(ui["no_sources"])
        return

    pages_label = ", ".join(ui["page_badge"].format(p=p) for p in pages)
    with st.expander(ui["sources_used"].format(pages=pages_label)):
        for src in sources:
            score = max(0.0, min(1.0, float(src["score"])))
            bar_pct = int(round(score * 100))
            snippet = src["text"][:700]
            if len(src["text"]) > 700:
                snippet += "..."
            st.markdown(
                f"""
                <div class="ss-source-card">
                    <div class="ss-source-meta">
                        <span class="ss-page-badge">{_escape_html(ui["page_badge"].format(p=src["page"]))}</span>
                        <span class="ss-score-wrap">
                            <span class="ss-score-bar">
                                <span class="ss-score-fill" style="width: {bar_pct}%;"></span>
                            </span>
                            {_escape_html(ui["similarity_label"].format(score=score))}
                        </span>
                    </div>
                    <p class="ss-source-text">{_escape_html_multiline(snippet)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_chat_interface(
    selected_language: str, ui: dict[str, str], api_key: str | None, model_name: str
) -> None:
    """Render the polished conversational workspace, starter prompts, and composer."""
    # Process any question triggered by clicking a suggested prompt button.
    pending = st.session_state.pending_question
    if pending:
        st.session_state.pending_question = None
        handle_question_submission(pending, selected_language, ui, api_key, model_name)

    answering_badge = ui["answering_in"].format(lang=_display_lang(selected_language))

    with st.container(border=True):
        # Chat panel header
        if st.session_state.chat_history:
            ch_left, ch_right = st.columns([4, 1.3], vertical_alignment="center")
            with ch_left:
                st.markdown(
                    f"""
                    <div class="ss-chat-header" style="border-bottom: none; padding-bottom: 0; margin-bottom: 0;">
                        <h3 class="ss-card-title">{_escape_html(ui["chat_title"])}</h3>
                        <span class="ss-lang-indicator">{_escape_html(answering_badge)}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with ch_right:
                st.button(
                    ui["new_chat_btn"],
                    on_click=clear_chat_history,
                    use_container_width=True,
                    type="secondary",
                )
            st.markdown(
                '<div class="ss-composer-divider" style="margin-top: 0.2rem;"></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="ss-chat-header">
                    <h3 class="ss-card-title">{_escape_html(ui["chat_title"])}</h3>
                    <span class="ss-lang-indicator">{_escape_html(answering_badge)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Suggested starter questions shown cleanly before the first message.
        suggestions = SUGGESTED_QUESTIONS.get(
            selected_language, SUGGESTED_QUESTIONS["English"]
        )
        if not st.session_state.chat_history:
            st.markdown(
                f"""
                <div class="ss-empty-chat">
                    <div class="ss-empty-icon">{PDF_ICON_SVG}</div>
                    <h4>{_escape_html(ui["empty_chat_title"])}</h4>
                    <p>{_escape_html(ui["empty_chat_desc"])}</p>
                </div>
                <div class="ss-suggestions-label">{_escape_html(ui["suggestions_label"])}</div>
                """,
                unsafe_allow_html=True,
            )
            col_a, col_b = st.columns(2)
            for idx, prompt_text in enumerate(suggestions):
                target_col = col_a if idx % 2 == 0 else col_b
                with target_col:
                    st.button(
                        prompt_text,
                        key=f"suggestion_{idx}",
                        use_container_width=True,
                        type="secondary",
                        on_click=queue_suggested_question,
                        args=(prompt_text,),
                    )

        # Chronological conversation bubbles
        for item in st.session_state.chat_history:
            st.markdown(
                f"""
                <div class="ss-chat-row-user">
                    <div class="ss-user-bubble">
                        <span class="ss-user-meta">{_escape_html(ui["user_label"])}</span>
                        {_escape_html(item['question'])}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            msg_lang = _display_lang(item.get("language", selected_language))
            with st.chat_message("assistant"):
                st.markdown(
                    f"""
                    <div class="ss-assistant-head">
                        <span class="ss-assistant-avatar">{ASSISTANT_ICON_SVG}</span>
                        <span class="ss-assistant-name">SchemeSaathi</span>
                        <span class="ss-msg-lang-chip">{_escape_html(msg_lang)}</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.markdown(item["answer"])
                render_source_references(item, ui)

        # Message composer bar with Enter-to-send support
        st.markdown('<div class="ss-composer-divider"></div>', unsafe_allow_html=True)
        with st.form("question_form", clear_on_submit=True):
            col_input, col_send = st.columns([5.15, 1.2], vertical_alignment="center")
            with col_input:
                user_question = st.text_input(
                    ui["input_label"],
                    placeholder=ui["input_placeholder"],
                    label_visibility="collapsed",
                )
            with col_send:
                send_clicked = st.form_submit_button(
                    ui["send_btn"],
                    type="primary",
                    use_container_width=True,
                )
        st.markdown(
            f'<p class="ss-composer-hint">{_escape_html(ui["composer_hint"])}</p>',
            unsafe_allow_html=True,
        )

        if send_clicked:
            cleaned = user_question.strip()
            if not cleaned:
                st.warning(ui["empty_question_warning"])
            else:
                succeeded = handle_question_submission(
                    cleaned, selected_language, ui, api_key, model_name
                )
                if succeeded:
                    st.rerun()


def render_footer(ui: dict[str, str]) -> None:
    """Render the disclaimer and simple footer."""
    st.markdown(
        f"""
        <div class="ss-disclaimer">
            <strong>{_escape_html(ui["disclaimer_prefix"])}</strong>
            <span>{_escape_html(ui["disclaimer_text"])}</span>
        </div>
        <div class="ss-footer">{_escape_html(ui["footer_text"])}</div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# PDF processing & question handling (uses existing rag.py unchanged)
# ---------------------------------------------------------------------------
def process_uploaded_pdf(uploaded_file, ui: dict[str, str]) -> None:
    """Validate, extract text, chunk, and embed a newly uploaded PDF."""
    filename = uploaded_file.name or "document.pdf"
    if not filename.lower().endswith(".pdf"):
        st.session_state.upload_error = ui["err_invalid_type"]
        return

    pdf_bytes = uploaded_file.getvalue()
    if len(pdf_bytes) == 0:
        st.session_state.upload_error = ui["err_empty_file"]
        return

    if len(pdf_bytes) > MAX_FILE_SIZE_BYTES:
        st.session_state.upload_error = ui["err_too_large"].format(
            size_mb=len(pdf_bytes) / (1024 * 1024), max_mb=MAX_FILE_SIZE_MB
        )
        return

    file_hash = hashlib.sha256(pdf_bytes).hexdigest()
    if st.session_state.doc_hash == file_hash:
        # Already processed in this session — avoid re-extracting and re-embedding.
        st.session_state.upload_error = None
        return

    try:
        with st.spinner(ui["spinner_reading"]):
            pages, total_pages = extract_text_from_pdf(pdf_bytes)
            chunks = chunk_text(pages)
            if not chunks:
                st.session_state.upload_error = ui["err_no_text"]
                return

            model = get_cached_embedding_model()
            embeddings = generate_embeddings(chunks, model)
    except ValueError as exc:
        st.session_state.upload_error = str(exc)
        return
    except RuntimeError as exc:
        st.session_state.upload_error = str(exc)
        return
    except Exception:
        st.session_state.upload_error = ui["err_generic_pdf"]
        return

    st.session_state.upload_error = None
    st.session_state.doc_hash = file_hash
    st.session_state.doc_name = filename
    st.session_state.doc_pages = total_pages
    st.session_state.doc_text_pages = len(pages)
    st.session_state.chunks = chunks
    st.session_state.embeddings = embeddings
    st.session_state.chat_history = []
    st.session_state.pending_question = None
    st.session_state.uploader_key += 1
    st.rerun()


def handle_question_submission(
    question: str,
    selected_language: str,
    ui: dict[str, str],
    api_key: str | None,
    model_name: str,
) -> bool:
    """Retrieve relevant chunks and generate a grounded answer via rag.py.

    Returns True when an answer was appended to chat history, False on error.
    """
    if not st.session_state.chunks:
        st.warning(ui["upload_first_warning"])
        return False

    try:
        with st.spinner(ui["spinner_searching"]):
            model = get_cached_embedding_model()
            retrieved = retrieve_relevant_chunks(
                question=question,
                chunks=st.session_state.chunks,
                chunk_embeddings=st.session_state.embeddings,
                model=model,
                api_key=api_key,
                model_name=model_name,
            )
            answer = generate_answer(
                question=question,
                retrieved_chunks=retrieved,
                language=selected_language,
                api_key=api_key,
                model_name=model_name,
            )

        source_pages = sorted({item["page"] for item in retrieved})
        st.session_state.chat_history.append(
            {
                "question": question,
                "answer": answer,
                "language": selected_language,
                "pages": source_pages,
                "sources": retrieved,
            }
        )
        return True
    except (ValueError, RuntimeError) as exc:
        st.error(str(exc))
        return False
    except Exception:
        st.error(ui["err_generic_answer"])
        return False


# ---------------------------------------------------------------------------
# Main application
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="SchemeSaathi – AI Government Scheme Assistant",
        page_icon="📄",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    init_session_state()
    inject_custom_css()

    # Reserve header slot so it renders with the language selected right below.
    header_placeholder = st.empty()

    # Language selector + live workflow stepper
    selected_language, ui = render_utility_bar()

    # Render branded header in the active language.
    with header_placeholder.container():
        render_header(ui)

    # Check API key availability without ever revealing the key.
    api_key = get_api_key()
    model_name = get_gemini_model_name(get_model_override())
    if not api_key:
        st.warning(ui["missing_key_warning"])

    # Pre-upload welcome OR active document + conversational workspace
    if not st.session_state.chunks:
        render_welcome_section(ui)
        render_upload_card(ui)
    else:
        render_active_document_card(ui)
        render_chat_interface(selected_language, ui, api_key, model_name)

    # Disclaimer & footer
    render_footer(ui)


if __name__ == "__main__":
    main()
