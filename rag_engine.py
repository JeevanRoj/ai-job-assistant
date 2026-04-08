import tempfile
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

load_dotenv()

def process_resume(pdf_file):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
        f.write(pdf_file.read())
        tmp_path = f.name

    loader = PyPDFLoader(tmp_path)
    pages = loader.load()
    os.unlink(tmp_path)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(pages)

    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore


def ask_question(vectorstore, question):
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.3)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
You are a professional career advisor. Use the resume content below to answer.

Resume content:
{context}

Question: {question}

Be specific, honest, and well-structured.
"""
    )

    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain.invoke(question)


def analyze_job_fit(vectorstore, job_description):
    score = ask_question(vectorstore, f"""
Job Description: {job_description}

Give a match percentage (0-100%) and explain in 3 bullet points why this candidate is or is not a good fit.
""")

    gaps = ask_question(vectorstore, f"""
Job Description: {job_description}

List 3-5 specific skills from the job description that are MISSING or weak in this resume.
""")

    cover = ask_question(vectorstore, f"""
Job Description: {job_description}

Write a professional 3-paragraph cover letter tailored to this job using the candidate's actual experience.
""")

    return score, gaps, cover