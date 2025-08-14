import streamlit as st
import fitz  # PyMuPDF
from transformers import pipeline

# Hugging Face token
HF_TOKEN = "hf_your_new_token_here"

@st.cache_resource
def load_models():
    try:
        summarizer = pipeline(
            "summarization",
            model="facebook/bart-large-cnn",
            use_auth_token=HF_TOKEN
        )
        return summarizer
    except Exception as e:
        st.error(f"❌ Failed to load model: {e}")
        return None

def extract_text_from_pdf(file):
    try:
        doc = fitz.open(stream=file.read(), filetype="pdf")
        text = ""
        for page in doc:
            text += page.get_text()
        return text
    except Exception as e:
        st.error(f"❌ Error reading PDF: {e}")
        return ""

# Streamlit UI
st.title("📄 PDF Summarizer (No Local Model Download)")

uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
if uploaded_file:
    st.info("🔍 Extracting text from PDF...")
    pdf_text = extract_text_from_pdf(uploaded_file)

    if pdf_text.strip():
        summarizer = load_models()
        if summarizer:
            try:
                st.info("📝 Summarizing...")
                summary = summarizer(pdf_text, max_length=200, min_length=50, do_sample=False)
                st.subheader("📌 Summary")
                st.write(summary[0]['summary_text'])
            except Exception as e:
                st.error(f"❌ Error during summarization: {e}")
    else:
        st.warning("⚠️ No text found in this PDF.")
