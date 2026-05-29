# AI-Powered ATS Resume Screener & Retrieval Service

An automated, high-performance backend REST API built with **FastAPI** and **Google Gemini 1.5 Flash**. This service parses unstructured PDF resumes, compares them against a target job description, and outputs a strongly-typed, structured JSON analysis detailing key matching metrics, keyword gaps, and interview recommendations.

## 🚀 Features
- **FastAPI Framework:** High-performance, asynchronous routing with auto-generated Swagger documentation.
- **Robust Text Extraction:** Handles unstructured binary streams using `pypdf` to extract raw text seamlessly.
- **LLM-Driven Analysis:** Utilizes Google's Gemini-1.5-Flash model via structured prompting to ensure accurate parsing.
- **Strict Data Validation:** Leverages Pydantic schemas to validate and enforce strict JSON data contracts from the AI model output.

---

## 🛠️ Tech Stack & Dependencies
- **Core:** Python 3.10+
- **Framework:** FastAPI, Uvicorn
- **AI Integration:** Google Generative AI (`google-generativeai`)
- **PDF Processing:** PyPDF
- **Data Validation:** Pydantic

---

## 💻 Installation & Setup

### 1. Clone the Repository
```bash
git clone [https://github.com/your-username/ai-resume-screener.git](https://github.com/your-username/ai-resume-screener.git)
cd ai-resume-screener
