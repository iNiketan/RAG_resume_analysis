"""
Flask web UI for Resume Analysis
Run: python app.py
Open: http://localhost:5000
"""

import os
import re
import json
import tempfile
from flask import Flask, render_template, request, flash
from main import load_resume_vectorstore, analyze_job

app = Flask(__name__)
app.secret_key = os.urandom(24).hex()


def parse_analysis_result(raw: str) -> dict:
    """Extract and parse JSON from LLM response (handles markdown code blocks)."""
    # Try to find JSON in the response
    json_match = re.search(r'\{[\s\S]*\}', raw)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass
    
    # Fallback: return raw as recommendations
    return {
        "matching_skills": [],
        "missing_skills": [],
        "match_percentage": 0,
        "recommendations": [raw] if raw else ["Could not parse analysis."]
    }


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "GET":
        # Pre-fill job description from jb.txt if it exists
        jd_text = ""
        if os.path.exists("jb.txt"):
            with open("jb.txt", "r", encoding="utf-8") as f:
                jd_text = f.read()
        return render_template("index.html", job_description=jd_text)

    # POST: Run analysis
    job_description = request.form.get("job_description", "").strip()
    pdf_file = request.files.get("resume_pdf")

    if not job_description:
        flash("Please enter a job description.", "error")
        return render_template("index.html", job_description="")

    pdf_path = "resume.pdf"
    if pdf_file and pdf_file.filename and pdf_file.filename.endswith(".pdf"):
        pdf_path = os.path.join(tempfile.gettempdir(), "uploaded_resume.pdf")
        pdf_file.save(pdf_path)
    elif not os.path.exists("resume.pdf"):
        flash("Please upload a resume PDF or place resume.pdf in the project folder.", "error")
        return render_template("index.html", job_description=job_description)

    try:
        vectorstore = load_resume_vectorstore(pdf_path)
        raw_result = analyze_job(job_description, vectorstore)
        result = parse_analysis_result(raw_result)
        return render_template("result.html", result=result, raw=raw_result)
    except Exception as e:
        flash(f"Analysis failed: {str(e)}", "error")
        return render_template("index.html", job_description=job_description)


if __name__ == "__main__":
    print("\n  Resume Analysis UI running at: http://localhost:5000\n")
    app.run(host="127.0.0.1", port=5000, debug=True)
