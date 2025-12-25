import os
import shutil
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from dotenv import load_dotenv

from rag_pipeline import get_rag_answer

load_dotenv()
app = FastAPI()

uploaded_pdf_path: str | None = None
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.get("/health")
def get_health():
    return {"status": "Ok"}

@app.post("/upload_pdf")
def upload_pdf(file: UploadFile = File(...)):
    global uploaded_pdf_path

    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed")

    dest = os.path.join(UPLOAD_DIR, file.filename)

    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    uploaded_pdf_path = dest
    
    return {"message": "PDF uploaded. Ready for questions.", "path": uploaded_pdf_path}

@app.post("/chat")
def chat(question: str = Form(...)):
    if not uploaded_pdf_path:
        raise HTTPException(status_code=400, detail="No PDF uploaded yet")
    
    answer = get_rag_answer(pdf_path=uploaded_pdf_path, question=question)
    return {"answer": answer}

@app.get("/", response_class=HTMLResponse)
def root():
    return RedirectResponse("/docs")