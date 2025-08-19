import os
import time
import tempfile
import base64
from io import BytesIO
import pdfplumber
import streamlit as st
from gtts import gTTS
import pyttsx3
import speech_recognition as sr
import requests
import pandas as pd
from transformers import pipeline, AutoTokenizer
import torch
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
from enum import Enum
import pytesseract
from PIL import Image
import hashlib
import json
from langdetect import detect

# Configuration
LANGUAGES = {
    "Auto-detect": {"code": "auto", "model": "llama3:instruct", "backup": "google/flan-t5-large"},
    "English": {"code": "en", "model": "llama3:instruct", "backup": "google/flan-t5-large"},
    "Hindi": {"code": "hi", "model": "llama3:instruct", "backup": "ai4bharat/indic-bert"},
    "Malayalam": {"code": "ml", "model": "llama3:instruct", "backup": "ai4bharat/indic-bert"},
    "Kannada": {"code": "kn", "model": "llama3:instruct", "backup": "ai4bharat/indic-bert"},
    "Tamil": {"code": "ta", "model": "llama3:instruct", "backup": "ai4bharat/indic-bert"},
    "French": {"code": "fr", "model": "llama3:instruct", "backup": "camembert-base"},
    "Spanish": {"code": "es", "model": "llama3:instruct", "backup": "bert-base-spanish"},
    "German": {"code": "de", "model": "llama3:instruct", "backup": "bert-base-german-dbmdz-cased"}
}

PROMPT_TEMPLATES = {
    "en": "You must respond in English only.\n" +
          "Answer the following question based on the provided context. Be concise and accurate.\nContext: {context}\nQuestion: {question}\nAnswer:",
    "hi": "आपको केवल हिंदी में उत्तर देना है।\n" +
          "प्रदान किए गए संदर्भ के आधार पर निम्नलिखित प्रश्न का उत्तर दें। संक्षिप्त और सटीक रहें।\nसंदर्भ: {context}\nप्रश्न: {question}\nउत्तर:",
    "ml": "നിങ്ങൾ മലയാളത്തിൽ മാത്രം മറുപടി നൽകണം.\n" +
          "നൽകിയിരിക്കുന്ന സന്ദർഭത്തെ അടിസ്ഥാനമാക്കി ഇനിപ്പറയുന്ന ചോദ്യത്തിന് ഉത്തരം നൽകുക. ചുരുക്കത്തിലും കൃത്യതയിലും ഉത്തരം നൽകുക.\nസന്ദർഭം: {context}\nചോദ്യം: {question}\nഉത്തരം:",
    "kn": "ನೀವು ಕನ್ನಡದಲ್ಲಿ ಮಾತ್ರ ಉತ್ತರಿಸಬೇಕು.\n" +
          "ನೀಡಲಾದ ಸಂದರ್ಭದ ಆಧಾರದ ಮೇಲೆ ಕೆಳಗಿನ ಪ್ರಶ್ನೆಗೆ ಉತ್ತರಿಸಿ. ಸಂಕ್ಷಿಪ್ತವಾಗಿ ಮತ್ತು ನಿಖರವಾಗಿ ಉತ್ತರಿಸಿ.\nಸಂದರ್ಭ: {context}\nಪ್ರಶ್ನೆ: {question}\nಉತ್ತರ:",
    "ta": "நீங்கள் தமிழில் மட்டுமே பதிலளிக்க வேண்டும்.\n" +
          "வழங்கப்பட்ட சூழலின் அடிப்படையில் பின்வரும் கேள்விக்கு பதிலளிக்கவும். சுருக்கமாகவும் துல்லியமாகவும் பதிலளிக்கவும்.\nசூழல்: {context}\nகேள்வி: {question}\nபதில்:",
    "fr": "Vous devez répondre uniquement en français.\n" +
          "Répondez à la question suivante en vous basant sur le contexte fourni. Soyez concis et précis.\nContexte: {context}\nQuestion: {question}\nRéponse:",
    "es": "Debe responder únicamente en español.\n" +
          "Responda la siguiente pregunta basándose en el contexto proporcionado. Sea conciso y preciso.\nContexto: {context}\nPregunta: {question}\nRespuesta:",
    "de": "Sie müssen ausschließlich auf Deutsch antworten.\n" +
          "Beantworten Sie die folgende Frage auf der Grundlage des bereitgestellten Kontexts. Seien Sie präzise und genau.\nKontext: {context}\nFrage: {question}\nAntwort:"
}

# Enums for settings
class InputMethod(Enum):
    TEXT = "Text"
    VOICE = "Voice"
    AUDIO_FILE = "Audio File"

class ModelStrategy(Enum):
    LLAMA_ONLY = "Llama-3 Only"
    BACKUP_ONLY = "Backup Only"
    FALLBACK = "Fallback (Recommended)"

# Initialize session state
def init_session_state():
    if "history" not in st.session_state:
        st.session_state.history = []
    if "audio_bytes" not in st.session_state:
        st.session_state.audio_bytes = {}
    if "document_text" not in st.session_state:
        st.session_state.document_text = ""
    if "document_name" not in st.session_state:
        st.session_state.document_name = ""
    if "conversation" not in st.session_state:
        st.session_state.conversation = []
    if "authenticated" not in st.session_state:
        st.session_state.authenticated = False
    if "current_model" not in st.session_state:
        st.session_state.current_model = ModelStrategy.FALLBACK.value
    if "auto_detected_language" not in st.session_state:
        st.session_state.auto_detected_language = "English"

# Authentication
def authenticate(username, password):
    users = {
        "admin": hashlib.sha256("admin123".encode()).hexdigest(),
        "user": hashlib.sha256("user123".encode()).hexdigest()
    }
    return users.get(username) == hashlib.sha256(password.encode()).hexdigest()

def login_section():
    with st.sidebar:
        st.subheader("Authentication")
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.button("Login"):
            if authenticate(username, password):
                st.session_state.authenticated = True
                st.success("Logged in successfully!")
            else:
                st.error("Invalid credentials")

# Document processing
def extract_text_from_file(uploaded_file):
    if uploaded_file.type == "application/pdf":
        with pdfplumber.open(uploaded_file) as pdf:
            text = "\n".join([page.extract_text() for page in pdf.pages if page.extract_text()])
        return text
    elif uploaded_file.type.startswith("image/"):
        image = Image.open(uploaded_file)
        text = pytesseract.image_to_string(image)
        return text
    else:
        st.error("Unsupported file type")
        return ""

def preprocess_text(text):
    text = text.replace('\n', ' ').replace('\r', '')
    text = ' '.join(text.split())
    return text

def detect_document_language(text: str) -> str:
    try:
        lang_code = detect(text)
        code_to_lang = {v["code"]: k for k, v in LANGUAGES.items()}
        return code_to_lang.get(lang_code, "English")
    except:
        return "English"

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    sentences = text.split('. ')
    chunks = []
    current_chunk = []
    current_length = 0
    
    for sentence in sentences:
        sentence_length = len(sentence.split())
        if current_length + sentence_length > chunk_size and current_chunk:
            chunks.append(". ".join(current_chunk) + ".")
            current_chunk = current_chunk[-overlap:] if overlap else []
            current_length = sum(len(s.split()) for s in current_chunk)
        current_chunk.append(sentence)
        current_length += sentence_length
    
    if current_chunk:
        chunks.append(". ".join(current_chunk) + ".")
    
    return chunks

# Speech functions
def text_to_speech(text: str, language_code: str) -> BytesIO:
    try:
        tts = gTTS(text=text, lang=language_code, slow=False)
        audio_bytes = BytesIO()
        tts.write_to_fp(audio_bytes)
        audio_bytes.seek(0)
        return audio_bytes
    except Exception as e:
        st.warning(f"gTTS failed, using pyttsx3 fallback: {str(e)}")
        engine = pyttsx3.init()
        if hasattr(st.session_state, 'speech_speed'):
            engine.setProperty('rate', 150 * st.session_state.speech_speed)
        audio_bytes = BytesIO()
        engine.save_to_file(text, "temp_audio.mp3")
        engine.runAndWait()
        with open("temp_audio.mp3", "rb") as f:
            audio_data = f.read()
        os.remove("temp_audio.mp3")
        return BytesIO(audio_data)

def autoplay_audio(audio_bytes: BytesIO):
    audio_base64 = base64.b64encode(audio_bytes.read()).decode('utf-8')
    audio_html = f"""
    <audio controls autoplay>
    <source src="data:audio/mp3;base64,{audio_base64}" type="audio/mp3">
    </audio>
    """
    st.components.v1.html(audio_html, height=50)

def record_audio():
    r = sr.Recognizer()
    with sr.Microphone() as source:
        st.info("Speak now...")
        audio = r.listen(source, timeout=10)
        st.success("Recording complete!")
    return audio

def transcribe_audio(audio, language_code: str):
    r = sr.Recognizer()
    try:
        text = r.recognize_google(audio, language=language_code)
        return text
    except sr.UnknownValueError:
        st.error("Could not understand audio")
        return None
    except sr.RequestError as e:
        st.error(f"Speech recognition error: {str(e)}")
        return None

# Question answering
def generate_answer_with_llama(question: str, context: str, language: str) -> str:
    try:
        lang_code = LANGUAGES[language]["code"]
        prompt_template = PROMPT_TEMPLATES[lang_code]
        prompt = prompt_template.format(context=context, question=question)

        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": LANGUAGES[language]["model"],
                "prompt": prompt,
                "stream": False
            },
            timeout=60
        )
        response.raise_for_status()
        return response.json().get("response", "").strip()
    except requests.exceptions.RequestException as e:
        st.error(f"Connection Error with Ollama: {str(e)}")
        return None
    except Exception as e:
        st.error(f"Unexpected Error calling Llama-3: {str(e)}")
        return None

def generate_answer_with_backup(question: str, context: str, language: str) -> str:
    backup_model = load_backup_model(language)
    lang_code = LANGUAGES[language]["code"]
    
    if "flan" in LANGUAGES[language]["backup"].lower():
        input_text = PROMPT_TEMPLATES[lang_code].format(
            context=context[:512], question=question[:128]
        )
        result = backup_model(input_text, max_length=200)
        return result[0]["generated_text"]
    elif "muril" in LANGUAGES[language]["backup"].lower():
        result = backup_model(question=question, context=context)
        return result["answer"]
    else:
        input_text = PROMPT_TEMPLATES[lang_code].format(
            context=context[:512], question=question[:128]
        )
        result = backup_model(input_text, max_length=200)
        return result[0]["generated_text"]

def get_answer(question: str, context: str, language: str) -> str:
    if st.session_state.current_model == ModelStrategy.LLAMA_ONLY.value:
        answer = generate_answer_with_llama(question, context, language)
    elif st.session_state.current_model == ModelStrategy.BACKUP_ONLY.value:
        answer = generate_answer_with_backup(question, context, language)
    else:
        answer = generate_answer_with_llama(question, context, language)
        if not answer:
            answer = generate_answer_with_backup(question, context, language)
    return answer

@st.cache_resource
def load_backup_model(language: str):
    model_name = LANGUAGES[language]["backup"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    try:
        if "flan" in model_name.lower():
            return pipeline(
                "text2text-generation",
                model=model_name,
                tokenizer=tokenizer,
                device=0 if torch.cuda.is_available() else -1
            )
        elif "muril" in model_name.lower():
            return pipeline(
                "question-answering",
                model=model_name,
                tokenizer=tokenizer,
                device=0 if torch.cuda.is_available() else -1
            )
        else:
            return pipeline(
                "text-generation",
                model=model_name,
                tokenizer=tokenizer,
                device=0 if torch.cuda.is_available() else -1
            )
    except Exception as e:
        st.error(f"Failed to load backup model: {str(e)}")
        return None

# Document operations
def summarize_document(text: str, language: str) -> str:
    chunks = chunk_text(text, chunk_size=3000, overlap=500)
    summaries = []
    
    for chunk in chunks:
        if language == "English":
            prompt = f"Summarize the following text in 3-5 sentences:\n{chunk}\nSummary:"
        else:
            lang_code = LANGUAGES[language]["code"]
            prompt = PROMPT_TEMPLATES[lang_code].format(
                context=chunk,
                question="Summarize this text in 3-5 sentences"
            )
        
        summary = get_answer(prompt, chunk, language)
        if summary:
            summaries.append(summary)
    
    return " ".join(summaries)

def translate_text(text: str, source_lang: str, target_lang: str) -> str:
    if source_lang == target_lang:
        return text
    
    prompt = f"Translate the following text from {source_lang} to {target_lang}:\n{text}\nTranslation:"
    return get_answer(prompt, text, target_lang)

def export_history(format: str = "json"):
    if format == "json":
        return json.dumps(st.session_state.history, indent=2)
    elif format == "csv":
        df = pd.DataFrame(st.session_state.history)
        return df.to_csv(index=False)
    else:
        return "\n".join([f"Q: {item['question']}\nA: {item['answer']}\n" for item in st.session_state.history])

# UI Components
def settings_section():
    with st.sidebar:
        st.title("Settings")
        
        if not st.session_state.authenticated:
            login_section()
            return False
        
        st.subheader("Language Settings")
        st.session_state.language = st.selectbox(
            "Language",
            ["Auto-detect"] + list(LANGUAGES.keys())[1:],
            index=0
        )
        
        st.subheader("Model Settings")
        st.session_state.current_model = st.radio(
            "Model Strategy:",
            [strategy.value for strategy in ModelStrategy],
            index=2
        )
        
        st.subheader("Input Settings")
        st.session_state.input_method = st.radio(
            "Input Method:",
            [method.value for method in InputMethod],
            index=0
        )
        
        st.subheader("Speech Settings")
        st.session_state.use_speech = st.checkbox(
            "Enable Speech Output",
            value=True
        )
        if st.session_state.use_speech:
            st.session_state.auto_play = st.checkbox(
                "Auto-play Answers",
                value=True
            )
            st.session_state.speech_speed = st.slider(
                "Speech Speed",
                min_value=0.5,
                max_value=2.0,
                value=1.0,
                step=0.1
            )
        
        st.subheader("Advanced")
        st.session_state.enable_conversation = st.checkbox(
            "Enable Conversation Mode",
            value=True
        )
        
        st.markdown("---")
        st.markdown("### About")
        st.markdown("""
        Advanced Document QA System with:
        - Multi-language support
        - Voice interaction
        - Document analysis
        """)
        return True

def document_upload_section():
    st.header("Document Processing")
    col1, col2 = st.columns([3, 1])
    
    with col1:
        uploaded_file = st.file_uploader(
            "Upload Document (PDF or Image)",
            type=["pdf", "png", "jpg", "jpeg"]
        )
    
    with col2:
        if st.button("Clear Document"):
            st.session_state.document_text = ""
            st.session_state.document_name = ""
            st.success("Document cleared")
    
    if uploaded_file is not None:
        with st.spinner("Processing document..."):
            st.session_state.document_text = preprocess_text(
                extract_text_from_file(uploaded_file)
            )
            st.session_state.document_name = uploaded_file.name
            
            # Auto-detect language if selected
            if st.session_state.language == "Auto-detect":
                detected_lang = detect_document_language(st.session_state.document_text)
                st.session_state.auto_detected_language = detected_lang
                st.info(f"Auto-detected language: {detected_lang}")
        
        st.success(f"Document loaded: {uploaded_file.name}")
        
        if st.button("Summarize Document"):
            current_lang = st.session_state.auto_detected_language if st.session_state.language == "Auto-detect" else st.session_state.language
            with st.spinner("Generating summary..."):
                summary = summarize_document(
                    st.session_state.document_text,
                    current_lang
                )
                st.subheader("Document Summary")
                st.write(summary)
                
                if st.session_state.use_speech:
                    lang_code = LANGUAGES[current_lang]["code"]
                    audio_bytes = text_to_speech(summary, lang_code)
                    autoplay_audio(audio_bytes)

def question_input_section():
    st.header("Question Input")
    question = ""
    
    if st.session_state.input_method == InputMethod.TEXT.value:
        question = st.text_input("Enter your question:", key="text_question")
    elif st.session_state.input_method == InputMethod.VOICE.value:
        if st.button("Record Question"):
            current_lang = st.session_state.auto_detected_language if st.session_state.language == "Auto-detect" else st.session_state.language
            lang_code = LANGUAGES[current_lang]["code"]
            audio = record_audio()
            question = transcribe_audio(audio, lang_code)
            if question:
                st.text_input("Transcribed Question:", value=question, key="voice_question")
    else:
        audio_file = st.file_uploader(
            "Upload Audio Question",
            type=["wav", "mp3"],
            key="audio_uploader"
        )
        if audio_file:
            current_lang = st.session_state.auto_detected_language if st.session_state.language == "Auto-detect" else st.session_state.language
            lang_code = LANGUAGES[current_lang]["code"]
            with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
                tmp_file.write(audio_file.read())
                tmp_file.close()
                with sr.AudioFile(tmp_file.name) as source:
                    audio = sr.Recognizer().record(source)
                os.unlink(tmp_file.name)
                question = transcribe_audio(audio, lang_code)
                if question:
                    st.text_input("Transcribed Question:", value=question, key="audio_question")
    
    return question

def process_question(question: str):
    if not question or not st.session_state.document_text:
        return
    
    with st.spinner("Generating answer..."):
        chunks = chunk_text(st.session_state.document_text)
        answers = []
        
        current_lang = st.session_state.auto_detected_language if st.session_state.language == "Auto-detect" else st.session_state.language
        
        for chunk in chunks:
            answer = get_answer(question, chunk, current_lang)
            if answer:
                answers.append(answer)
        
        if answers:
            final_answer = " ".join(answers)
            st.subheader("Answer:")
            st.write(final_answer)
            
            if st.session_state.use_speech and st.session_state.auto_play:
                lang_code = LANGUAGES[current_lang]["code"]
                audio_bytes = text_to_speech(final_answer, lang_code)
                st.session_state.audio_bytes[len(st.session_state.history)] = audio_bytes
                autoplay_audio(audio_bytes)
            
            # Add to history and conversation
            history_entry = {
                "document": st.session_state.document_name,
                "question": question,
                "answer": final_answer,
                "language": current_lang,
                "model": st.session_state.current_model,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            }
            st.session_state.history.append(history_entry)
            st.session_state.conversation.append(history_entry)
        else:
            st.error("Failed to generate answer")

def conversation_section():
    if not st.session_state.enable_conversation:
        return
    
    st.header("Conversation")
    
    if not st.session_state.conversation:
        st.info("No conversation yet. Ask a question to start.")
        return
    
    for i, exchange in enumerate(st.session_state.conversation):
        st.markdown(f"**Q{i+1}:** {exchange['question']}")
        st.markdown(f"**A{i+1}:** {exchange['answer']}")
        
        if st.button(f"Play Answer {i+1}", key=f"play_conv_{i}"):
            if i in st.session_state.audio_bytes:
                audio_bytes = st.session_state.audio_bytes[i]
            else:
                lang_code = LANGUAGES[exchange['language']]["code"]
                audio_bytes = text_to_speech(exchange['answer'], lang_code)
                st.session_state.audio_bytes[i] = audio_bytes
            autoplay_audio(audio_bytes)
        
        st.markdown("---")

def analysis_dashboard_tab():
    st.header("Analysis Dashboard")
    
    if not st.session_state.history:
        st.info("No history to analyze")
        return
    
    df = pd.DataFrame(st.session_state.history)
    
    st.subheader("Basic Statistics")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Questions", len(df))
    with col2:
        st.metric("Average Answer Length", f"{df['answer'].str.len().mean():.1f} chars")
    with col3:
        st.metric("Languages Used", df['language'].nunique())
    
    st.subheader("Answer Length Distribution")
    st.bar_chart(df['answer'].str.len())
    
    st.subheader("Language Distribution")
    lang_counts = df['language'].value_counts()
    st.bar_chart(lang_counts)
    
    st.subheader("Model Usage")
    model_counts = df['model'].value_counts()
    st.bar_chart(model_counts)

def history_tab():
    st.header("Question/Answer History")
    
    if not st.session_state.history:
        st.info("No history yet")
        return
    
    st.subheader("Export Options")
    export_format = st.radio(
        "Export Format:",
        ["JSON", "CSV", "Text"],
        horizontal=True
    )
    
    if st.button("Export History"):
        export_data = export_history(export_format.lower())
        st.download_button(
            label="Download Export",
            data=export_data,
            file_name=f"qa_history.{export_format.lower()}",
            mime="text/plain" if export_format != "CSV" else "text/csv"
        )
    
    for i, item in enumerate(st.session_state.history):
        with st.expander(f"Q: {item['question']} - {item['timestamp']}"):
            st.write(f"**Document:** {item['document']}")
            st.write(f"**Language:** {item['language']}")
            st.write(f"**Model:** {item.get('model', 'Unknown')}")
            st.write(f"**Answer:** {item['answer']}")
            
            if st.button(f"Play Answer", key=f"play_{i}"):
                if i in st.session_state.audio_bytes:
                    audio_bytes = st.session_state.audio_bytes[i]
                else:
                    lang_code = LANGUAGES[item['language']]["code"]
                    audio_bytes = text_to_speech(item['answer'], lang_code)
                    st.session_state.audio_bytes[i] = audio_bytes
                autoplay_audio(audio_bytes)
            
            if st.button(f"Translate to English", key=f"translate_{i}"):
                with st.spinner("Translating..."):
                    translation = translate_text(
                        item['answer'],
                        item['language'],
                        "English"
                    )
                    st.write(f"**Translation:** {translation}")

# Main app
def main():
    st.set_page_config(
        page_title="Advanced Document QA",
        page_icon=":books:",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    init_session_state()
    
    # Sidebar settings
    if not settings_section():
        st.warning("Please login to access the application")
        return
    
    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "Document QA", 
        "Conversation", 
        "Analysis Dashboard", 
        "History"
    ])
    
    with tab1:
        document_upload_section()
        question = question_input_section()
        if st.button("Get Answer") or question:
            process_question(question)
    
    with tab2:
        conversation_section()
    
    with tab3:
        analysis_dashboard_tab()
    
    with tab4:
        history_tab()

if __name__ == "__main__":
    main()