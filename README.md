# 🧠 Intelligent Resume Intelligence Agent (RAG + LLM)

An end-to-end Agentic AI system that analyzes a resume against a job description using Retrieval-Augmented Generation (RAG), local embeddings, and a hosted LLM (Groq).

Built with production-oriented architecture focusing on cost efficiency, modularity, and scalability.

---

## 🚀 Features

- 📄 Resume parsing from PDF
- 🧠 Local semantic embeddings (HuggingFace)
- 🗂 FAISS vector database for similarity search
- 🔍 Retrieval-Augmented Generation (RAG)
- 🤖 LLM reasoning via Groq (LLaMA 3)
- 📊 Skill gap analysis
- 📈 Match percentage estimation
- 🛠 Resume improvement suggestions
- 🌐 Flask-based web interface
- 💸 Cost-efficient architecture (local embeddings + hosted LLM)

---

## 🏗 System Architecture

```
User Input (jb.txt / Web UI)
        ↓
Resume Loader (PDF)
        ↓
Chunking (Recursive Splitter)
        ↓
Local Embeddings (MiniLM)
        ↓
FAISS Vector Store
        ↓
Similarity Retrieval
        ↓
Groq LLM (Reasoning)
        ↓
Structured JSON Output
        ↓
Web Interface (Flask)
```

---

## 🛠 Tech Stack

- Python
- Flask
- LangChain (modular components)
- FAISS (vector search)
- HuggingFace Sentence Transformers
- Groq API (LLaMA 3 models)
- Pydantic (structured outputs)

---

## 💡 Why This Project?

Most resume matchers are keyword-based.

This system:

- Uses semantic search instead of keyword matching
- Retrieves only relevant resume sections
- Uses LLM reasoning for deeper analysis
- Provides structured, actionable output
- Is optimized for cost efficiency

This mirrors how production AI systems are built.

---

## 📸 Screenshots

### Input form

![Input form](images/img1.png)

### Analysis result

![Analysis result](images/img2.png)

---

## 📦 Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/resume-intelligence-agent.git
cd resume-intelligence-agent
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Setup

1. Copy the example env file and add your Groq API key:

   ```bash
   cp .env.example .env
   ```

2. Edit `.env` and set your `GROQ_API_KEY` (get one at [console.groq.com](https://console.groq.com)).

## Usage

### Web UI (recommended)

```bash
python app.py
```

Open [http://localhost:5000](http://localhost:5000), upload your resume (or use `resume.pdf` in the project folder), paste the job description, and click **Analyze Resume**.

### CLI

1. Place `resume.pdf` in the project root.
2. Put the job description in `jb.txt`.
3. Run:

   ```bash
   python main.py
   ```

Output will print to the terminal.

## Project Structure

```
resume_analysis/
├── app.py           # Flask web app
├── main.py          # Core logic (RAG, LLM analysis)
├── jb.txt           # Job description (for CLI)
├── resume.pdf       # Your resume (or upload via UI)
├── .env             # API key (not committed)
├── .env.example     # Template for .env
├── images/          # Screenshots for README
└── templates/       # Flask HTML templates
```
