from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
import pypdf
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = FastAPI(title="Local High-Performance ATS Resume Screener API")

class ScreeningResult(BaseModel):
    match_percentage: int
    matched_keywords: list[str]
    missing_keywords: list[str]
    summary_evaluation: str
    recommendation: str

def extract_text_from_pdf(file: UploadFile) -> str:
    try:
        reader = pypdf.PdfReader(file.file)
        text = ""
        for page in reader.pages:
            text += page.extract_text() or ""
        return text
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse PDF: {str(e)}")

@app.post("/api/v1/screen", response_model=ScreeningResult)
async def screen_resume(
    job_description: str = Form(...),
    resume_file: UploadFile = File(...)
):
    if not resume_file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    resume_text = extract_text_from_pdf(resume_file)
    if not resume_text.strip():
        raise HTTPException(status_code=400, detail="PDF is empty or unreadable.")

    # 1. Compute Mathematical Match Percentage using Vectorization (Cosine Similarity)
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf_matrix = vectorizer.fit_transform([job_description, resume_text])
    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    match_percentage = int(similarity * 100)

    # 2. Extract Common Industry Keywords
    # Define a standard dictionary of core backend engineering keywords to scan for
    tech_keywords = [
        "python", "java", "sql", "fastapi", "spring boot", "rest api", "microservices",
        "docker", "kubernetes", "aws", "azure", "git", "linux", "multithreading", 
        "databases", "ci/cd", "mongodb", "postgresql", "redis", "pandas", "numpy"
    ]
    
    matched = []
    missing = []
    
    jd_lower = job_description.lower()
    resume_lower = resume_text.lower()
    
    for kw in tech_keywords:
        in_jd = re.search(r'\b' + re.escape(kw) + r'\b', jd_lower)
        in_resume = re.search(r'\b' + re.escape(kw) + r'\b', resume_lower)
        
        if in_jd and in_resume:
            matched.append(kw.upper())
        elif in_jd and not in_resume:
            missing.append(kw.upper())

    # 3. Generate Structured Recommendation based on Matrix Score
    if match_percentage >= 50:
        rec = "Shortlist for Interview"
        summary = f"The candidate profile shows a strong mathematical alignment of {match_percentage}% with the job description architecture."
    elif match_percentage >= 30:
        rec = "Hold for Secondary Review"
        summary = "The profile meets core linguistic markers but lacks certain contextual technical frameworks required for the role."
    else:
        rec = "Reject"
        summary = "Significant discrepancy detected between target operational keywords and the submitted document schema."

    return {
        "match_percentage": match_percentage,
        "matched_keywords": matched,
        "missing_keywords": missing,
        "summary_evaluation": summary,
        "recommendation": rec
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8080, reload=True)

