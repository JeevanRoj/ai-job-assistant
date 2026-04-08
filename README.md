# AI Job Application Assistant

An AI-powered tool that analyzes your resume against any job description and gives you:
- Match score (0-100%)
- Skills gap analysis
- Tailored cover letter

## Built With
- Python
- LangChain
- FAISS (Vector Database)
- OpenAI GPT-3.5
- Streamlit

## How to Run

1. Clone this repo
2. Install dependencies:
   pip install -r requirements.txt
3. Add your OpenAI API key to .env:
   OPENAI_API_KEY=your-key-here
4. Run the app:
   streamlit run app.py

## Features
- Upload resume as PDF
- Paste any job description
- Get instant AI analysis
- Download tailored cover letter
