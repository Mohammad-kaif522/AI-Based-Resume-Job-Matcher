import pandas as pd
import streamlit as st

from matcher import match_jobs, read_resume

st.set_page_config(page_title="Resume Job Matcher")
st.title("AI Resume–Job Matcher")

resume = st.file_uploader("Upload your resume", type=["pdf", "docx", "txt"])
custom = st.text_area("Paste a job description (leave empty to use jobs.csv)")

if resume and st.button("Match"):
    try:
        text = read_resume(resume, resume.name)
    except ValueError as e:
        st.error(str(e))
        st.stop()
    jobs = (pd.DataFrame([{"title": "Pasted job", "description": custom}])
            if custom.strip() else pd.read_csv("jobs.csv"))
    with st.spinner("Matching..."):
        result, method = match_jobs(text, jobs)
    st.caption(f"Similarity method: {method}")
    for row in result.itertuples():
        st.subheader(f"{row.title}: {row.score}%")
        st.progress(min(row.score / 100, 1.0))
        st.write("**Matched:**", row.matched or "none")
        st.write("**Missing:**", row.missing or "none")
