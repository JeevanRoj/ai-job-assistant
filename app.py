import streamlit as st
from rag_engine import process_resume, analyze_job_fit

st.set_page_config(page_title="AI Job Assistant", layout="wide")

st.title("AI Job Application Assistant")
st.caption("Upload your resume + paste a job description to get your match score, skill gaps, and a tailored cover letter.")

st.divider()

col1, col2 = st.columns(2)

with col1:
    st.subheader("Your Resume")
    resume_file = st.file_uploader("Upload PDF", type=["pdf"])
    if resume_file:
        st.success("Resume uploaded!")

with col2:
    st.subheader("Job Description")
    job_desc = st.text_area(
        "Paste the full job description here",
        height=250,
        placeholder="Copy and paste the job posting here..."
    )

st.divider()

if st.button("Analyze My Fit", type="primary", use_container_width=True):
    if not resume_file:
        st.error("Please upload your resume PDF.")
    elif not job_desc.strip():
        st.error("Please paste a job description.")
    else:
        with st.spinner("Analyzing... please wait 30-60 seconds"):
            try:
                vectorstore = process_resume(resume_file)
                score, gaps, cover_letter = analyze_job_fit(vectorstore, job_desc)

                tab1, tab2, tab3 = st.tabs(["Match Score", "Skills Gap", "Cover Letter"])

                with tab1:
                    st.subheader("How well do you match?")
                    st.info(score)

                with tab2:
                    st.subheader("What skills are you missing?")
                    st.warning(gaps)

                with tab3:
                    st.subheader("Your tailored cover letter")
                    st.write(cover_letter)
                    st.download_button(
                        label="Download Cover Letter",
                        data=cover_letter,
                        file_name="cover_letter.txt"
                    )

            except Exception as e:
                st.error(f"Something went wrong: {e}")
                st.info("Check that your OPENAI_API_KEY in .env is correct.")