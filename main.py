import os
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
import pypdf
import google.generativeai as genai
import json

app = FastAPI(title="AI-Powered ATS Resume Screener API")

# Configure Google Gemini API
# Get your free API key from Google AI Studio (https://aistudio.google.com/)
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
genai.configure(api_key=GEMINI_API_KEY)

# Define the expected JSON output format using Pydantic
class ScreeningResult(BaseModel):
    match_percentage: int
    matched_keywords: list[str]
    missing_keywords: list[str]
    summary_evaluation: str
    recommendation: str

def extract_text_from_pdf(file: UploadFile) -> str:
    """Helper function to read and extract text from an uploaded PDF file."""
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
    # 1. Ensure the uploaded file is a PDF
    if not resume_file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF resume files are accepted.")

    # 2. Extract text from the resume
    resume_text = extract_text_from_pdf(resume_file)
    if not resume_text.strip():
        raise HTTPException(status_code=400, detail="The uploaded PDF appears to be empty or unreadable.")

    # 3. Construct a strict structured prompt for Gemini
    prompt = f"""
    You are an expert FAANG Applicant Tracking System (ATS) optimization engine. 
    Analyze the following Candidate Resume against the target Job Description.
    
    Job Description:
    \"\"\"{job_description}\"\"\"
    
    Candidate Resume Text:
    \"\"\"{resume_text}\"\"\"
    
    Provide your evaluation strictly as a valid JSON object matching this exact schema:
    {{
        "match_percentage": <int between 0 and 100>,
        "matched_keywords": [<list of core tech stack keywords found in both>],
        "missing_keywords": [<list of important tech stack keywords or requirements mentioned in the JD but missing from the resume>],
        "summary_evaluation": "<A concise 3-sentence summary analyzing the candidate's core strengths and technical gaps>",
        "recommendation": "<Either 'Shortlist for Interview', 'Hold for Secondary Review', or 'Reject'>"
    }}
    Do not add markdown formatting, backticks, or text outside of the JSON block. Return pure raw JSON string.
    """

    try:
        # 4. Invoke the Gemini Model (gemini-1.5-flash is extremely fast and efficient for text tasks)
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(prompt)
        
        # 5. Clean and parse the JSON string response
        response_text = response.text.strip()
        # strip markdown code blocks if the model ignored instructions and added them
        if response_text.startswith("```json"):
            response_text = response_text.replace("```json", "").replace("```", "").strip()
        elif response_text.startswith("```"):
            response_text = response_text.replace("```", "").strip()

        result_data = json.loads(response_text)
        return result_data

    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="AI returned invalid formatting. Please try again.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal Server Error during AI inference: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main.py:app", host="127.0.0.1", port=8000, reload=True)