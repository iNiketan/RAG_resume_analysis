from typing import List
from pydantic import BaseModel
import os

from dotenv import load_dotenv

# Document loading
from langchain_community.document_loaders import PyPDFLoader

# Text splitting
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Local embeddings (FREE)
from langchain_community.embeddings import HuggingFaceEmbeddings

# Vector store
from langchain_community.vectorstores import FAISS

# Groq client
from groq import Groq


# ==============================
# 1. CONFIG
# ==============================

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not set. Copy .env.example to .env and add your key.")

client = Groq(api_key=GROQ_API_KEY)

# ==============================
# 2. LOAD AND PREPARE RESUME (RAG)
# ==============================

def load_resume_vectorstore(pdf_path="resume.pdf"):
    print("Loading resume...")

    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = text_splitter.split_documents(docs)

    # FREE local embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    vectorstore = FAISS.from_documents(chunks, embeddings)

    print("Resume embedded successfully.\n")
    return vectorstore


# ==============================
# 3. STRUCTURED OUTPUT MODEL
# ==============================

class FinalAnalysis(BaseModel):
    matching_skills: List[str]
    missing_skills: List[str]
    match_percentage: float
    recommendations: List[str]


# ==============================
# 4. LLM CALL (Groq)
# ==============================

def call_llm(prompt: str):

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",  # fast + free
        messages=[
            {"role": "system", "content": "You are an expert AI Resume Analyst."},
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    return response.choices[0].message.content


# ==============================
# 5. MAIN ANALYSIS LOGIC
# ==============================

def analyze_job(job_description: str, vectorstore):

    print("Retrieving relevant resume sections...\n")

    retrieved_docs = vectorstore.similarity_search(job_description, k=4)
    context = " ".join([doc.page_content for doc in retrieved_docs])

    print("Running AI Resume Agent...\n")

    prompt = f"""
    JOB DESCRIPTION:
    {job_description}

    RESUME CONTEXT:
    {context}

    Perform:
    1. Extract technical skills from JD
    2. Extract technical skills from resume
    3. Compare skills
    4. Estimate match percentage
    5. Suggest resume improvements
    6. Suggest learning roadmap

    Return STRICT JSON:

    {{
        "matching_skills": [],
        "missing_skills": [],
        "match_percentage": 0,
        "recommendations": []
    }}
    """

    response = call_llm(prompt)

    return response


# ==============================
# 6. CLI ENTRY POINT
# ==============================

if __name__ == "__main__":

    print("==== Intelligent Resume Agent (Groq Version) ====\n")

    vectorstore = load_resume_vectorstore("resume.pdf")

    print("Reading job description from jd.txt...\n")
    
    with open("jb.txt", "r", encoding="utf-8") as f:
        job_description = f.read().strip()

    result = analyze_job(job_description, vectorstore)

    print("\n==== FINAL OUTPUT ====\n")
    print(result)
