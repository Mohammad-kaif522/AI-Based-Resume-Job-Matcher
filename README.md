# AI Resume–Job Matcher

Ranks jobs against a resume and lists missing skills.

## Run
    pip install -r requirements.txt
    streamlit run app.py
    python matcher.py resume.pdf     # command line version

The first run downloads the MiniLM model (needs internet).

## How it works
1. Extract text from PDF, DOCX or TXT.
2. Find skills with a keyword dictionary.
3. Compare meaning using sentence embeddings (TF-IDF if the model can't load).
4. Score = 60% skill coverage + 40% text similarity.

## Limitations
- Only skills listed in `SKILLS` are detected.
- The weights are hand-picked, not learned from hiring data.
- A score is a guide, not a prediction of getting shortlisted.
- Sample jobs are made up for testing.
