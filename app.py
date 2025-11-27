# app.py
import streamlit as st
import pdfplumber
import docx
import re
import joblib
from io import BytesIO
from preprocess import clean_text

# ------------------ Helpers ------------------

CYBER_SKILLS = [
    "python", "linux", "tcp/ip", "nmap", "wireshark", "burp suite",
    "sql", "networking", "aws", "azure", "siem", "splunk",
    "vulnerability", "penetration testing", "ethical hacking",
    "incident response", "forensics", "firewalls", "kali linux"
]

def load_model():
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    return model, vectorizer

def extract_text_from_pdf(file) -> str:
    text = ""
    with pdfplumber.open(file) as pdf:
        for page in pdf.pages:
            content = page.extract_text()
            if content:
                text += content + "\n"
    return text

def extract_text_from_docx(file) -> str:
    doc = docx.Document(file)
    return "\n".join([p.text for p in doc.paragraphs])

def extract_email(text: str) -> str:
    match = re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    return match[0] if match else "Not found"

def extract_phone(text: str) -> str:
    match = re.findall(r"\+?\d[\d\-\s]{8,}\d", text)
    return match[0] if match else "Not found"

def extract_name(text: str) -> str:
    # Simple heuristic: first non-empty line with 2–4 words
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if not lines:
        return "Not found"
    first = lines[0]
    if 1 < len(first.split()) <= 4:
        return first
    return first if len(first.split()) <= 6 else "Not found"

def extract_skills(text: str):
    text_low = text.lower()
    found = []
    for s in CYBER_SKILLS:
        if s in text_low:
            found.append(s)
    return sorted(set(found)) if found else ["Not detected"]

def predict_category(text: str, model, vectorizer) -> str:
    cleaned = clean_text(text)
    X = vectorizer.transform([cleaned])
    return model.predict(X)[0]

def compute_match(required_skills, resume_skills):
    if not required_skills:
        return 0, 0
    resume_set = set([s.lower() for s in resume_skills])
    req_set = set([s.strip().lower() for s in required_skills if s.strip()])
    matched = req_set.intersection(resume_set)
    if not req_set:
        return 0, 0
    score = int(len(matched) / len(req_set) * 100)
    return score, len(matched)

# ------------------ Streamlit UI ------------------

st.set_page_config(page_title="Cybersecurity Resume Parser", page_icon="🛡️", layout="wide")

st.title("🛡️ Cybersecurity Resume Parser (Streamlit)")
st.write("Upload a resume (PDF/DOCX). The app will extract key details, predict the role, and check skill match.")

col1, col2 = st.columns([2, 1])

with col2:
    st.subheader("Job Requirements")
    required_category = st.text_input("Required Category (optional)", value="Cybersecurity Analyst")
    required_skills_input = st.text_input(
        "Required skills (comma separated)",
        value="python, linux, networking, siem"
    )
    required_skills = [s.strip() for s in required_skills_input.split(",") if s.strip()]
    shortlist_threshold = st.slider("Shortlist threshold (%)", 0, 100, 50, 5)

with col1:
    uploaded_file = st.file_uploader("Upload resume (PDF or DOCX)", type=["pdf", "docx"])

    if uploaded_file is not None:
        # Read text
        if uploaded_file.name.lower().endswith(".pdf"):
            text = extract_text_from_pdf(BytesIO(uploaded_file.read()))
        else:
            text = extract_text_from_docx(uploaded_file)

        if not text.strip():
            st.error("Could not read any text from the file. Check the format.")
        else:
            # Load model
            try:
                model, vectorizer = load_model()
            except Exception as e:
                st.error("Model files not found. Run train_model.py first.")
                st.stop()

            # Extract info
            name = extract_name(text)
            email = extract_email(text)
            phone = extract_phone(text)
            skills = extract_skills(text)

            # Predict category
            predicted_cat = predict_category(text, model, vectorizer)

            # Compute skill match
            score, matched_count = compute_match(required_skills, skills)

            # Decide shortlisted / not
            shortlisted = score >= shortlist_threshold

            st.subheader("📄 Extracted Information")
            st.write(f"**Name:** {name}")
            st.write(f"**Email:** {email}")
            st.write(f"**Phone:** {phone}")
            st.write(f"**Detected Skills:** {', '.join(skills)}")

            st.subheader("🤖 AI Prediction")
            st.write(f"**Predicted Category:** {predicted_cat}")

            st.subheader("🎯 Match Result")
            st.write(f"**Required Skills:** {', '.join(required_skills) if required_skills else 'None'}")
            st.write(f"**Skills Matched:** {matched_count}")
            st.write(f"**Match Score:** {score}%")

            if shortlisted:
                st.success("✅ Status: SHORTLISTED")
            else:
                st.warning("⚠️ Status: NOT SHORTLISTED")

            with st.expander("Show raw extracted text"):
                st.text(text)
    else:
        st.info("👆 Upload a resume file to begin.")

