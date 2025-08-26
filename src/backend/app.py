from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import nltk
import os
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

# File parsing libraries
from PyPDF2 import PdfReader
import docx
import openpyxl

# Download stopwords if not already
nltk.download("punkt")
nltk.download("stopwords")

from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize

app = Flask(__name__, template_folder="../frontend/templates")
CORS(app)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- Summarizer Function ---
def summarize_text(text, num_sentences=3):
    sentences = sent_tokenize(text)
    if len(sentences) <= num_sentences:
        return text

    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(stop_words=stopwords.words("english"))
    X = vectorizer.fit_transform(sentences)

    # Sentence scores
    scores = np.array(X.sum(axis=1)).ravel()

    # Pick top N sentences
    top_sentence_indices = scores.argsort()[-num_sentences:][::-1]
    summary = " ".join([sentences[i] for i in top_sentence_indices])
    return summary

# --- Serve Frontend ---
@app.route("/")
def home():
    return render_template("index.html")

# --- API: Summarize raw text ---
@app.route("/summarize", methods=["POST"])
def summarize():
    data = request.json
    text = data.get("text", "")
    if not text.strip():
        return jsonify({"error": "No text provided"}), 400
    
    summary = summarize_text(text)
    return jsonify({"summary": summary})

# --- API: Summarize uploaded file ---
@app.route("/summarize-file", methods=["POST"])
def summarize_file():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files["file"]
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    text = ""
    if file.filename.endswith(".pdf"):
        reader = PdfReader(filepath)
        for page in reader.pages:
            text += page.extract_text() or ""
    elif file.filename.endswith(".docx"):
        doc = docx.Document(filepath)
        for para in doc.paragraphs:
            text += para.text + "\n"
    elif file.filename.endswith(".txt"):
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            text = f.read()
    elif file.filename.endswith(".xlsx"):
        wb = openpyxl.load_workbook(filepath)
        for sheet in wb.sheetnames:
            ws = wb[sheet]
            for row in ws.iter_rows(values_only=True):
                text += " ".join([str(cell) for cell in row if cell]) + "\n"
    else:
        return jsonify({"error": "Unsupported file format"}), 400

    if not text.strip():
        return jsonify({"error": "Could not extract text"}), 400

    summary = summarize_text(text)
    return jsonify({"summary": summary})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
