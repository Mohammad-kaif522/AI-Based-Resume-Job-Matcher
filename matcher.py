"""Resume-job matcher: semantic similarity + skill-gap analysis."""
import re
import sys
from functools import lru_cache

import pandas as pd
import pdfplumber
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# canonical skill -> spellings to look for. Add your own here.
SKILLS = {
    "Python": ["python"], "Java": ["java"], "C++": ["c++"],
    "JavaScript": ["javascript"], "SQL": ["sql", "mysql", "postgresql"],
    "Excel": ["excel"], "Power BI": ["power bi", "powerbi"], "Tableau": ["tableau"],
    "Pandas": ["pandas"], "NumPy": ["numpy"], "Statistics": ["statistics"],
    "Data Analysis": ["data analysis", "data analytics"],
    "Machine Learning": ["machine learning", "scikit-learn", "sklearn"],
    "Deep Learning": ["deep learning", "tensorflow", "pytorch"],
    "NLP": ["nlp", "natural language processing", "sentiment analysis"],
    "Git": ["git", "github"], "Flask": ["flask"], "Django": ["django"],
    "REST APIs": ["rest api", "rest apis", "restful"], "AWS": ["aws"],
    "Docker": ["docker"],
}


def read_resume(file, name):
    """file: path or file-like object. name: file name, used for the type."""
    name = name.lower()
    if name.endswith(".pdf"):
        with pdfplumber.open(file) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    elif name.endswith(".docx"):
        text = "\n".join(p.text for p in Document(file).paragraphs)
    elif name.endswith(".txt"):
        data = file.read() if hasattr(file, "read") else open(file, "rb").read()
        text = data.decode("utf-8", errors="ignore")
    else:
        raise ValueError("Use a PDF, DOCX or TXT file.")
    if not text.strip():
        raise ValueError("No text found. Is the resume a scanned image?")
    return text


def extract_skills(text):
    text = " ".join(text.lower().split())
    return {
        skill for skill, names in SKILLS.items()
        if any(re.search(rf"(?<![\w+]){re.escape(n)}(?![\w+])", text) for n in names)
    }


@lru_cache(maxsize=1)
def load_model():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer("all-MiniLM-L6-v2")
    except Exception as e:
        print(f"Semantic model unavailable, using TF-IDF: {e}", file=sys.stderr)
        return None


def embed(model, text, size=150):
    # The model truncates long input, so encode in chunks and average.
    words = text.split()
    chunks = [" ".join(words[i:i + size]) for i in range(0, len(words), size)]
    return model.encode(chunks).mean(axis=0)


def similarity(resume, descriptions):
    model = load_model()
    if model is None:
        m = TfidfVectorizer(stop_words="english").fit_transform([resume, *descriptions])
        return cosine_similarity(m[:1], m[1:])[0], "TF-IDF (keyword)"
    vectors = [embed(model, t) for t in [resume, *descriptions]]
    return cosine_similarity(vectors[:1], vectors[1:])[0], "Semantic (MiniLM)"


def match_jobs(resume, jobs):
    """jobs: DataFrame with 'title' and 'description' columns."""
    scores, method = similarity(resume, jobs["description"].tolist())
    have = extract_skills(resume)
    rows = []
    for (_, job), sim in zip(jobs.iterrows(), scores):
        need = extract_skills(job["description"])
        sim = max(0.0, float(sim))
        coverage = len(have & need) / len(need) if need else None
        score = sim if coverage is None else 0.6 * coverage + 0.4 * sim
        rows.append({
            "title": job["title"],
            "score": round(score * 100, 1),
            "matched": ", ".join(sorted(have & need)),
            "missing": ", ".join(sorted(need - have)),
        })
    return pd.DataFrame(rows).sort_values("score", ascending=False), method


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python matcher.py your_resume.pdf")
    result, method = match_jobs(read_resume(sys.argv[1], sys.argv[1]),
                                pd.read_csv("jobs.csv"))
    print(f"Method: {method}\n")
    print(result.to_string(index=False))
