from fastapi import FastAPI, UploadFile, File, BackgroundTasks, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

import fitz
import tempfile
import os
import uuid
import re
import wave
import requests

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import whisper
from TTS.api import TTS

# ---------------- App Setup ----------------

app = FastAPI(title="Hybrid RAG Audio Assistant")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VOICE_PATH = os.path.join(BASE_DIR, "voices", "default.wav")
assert os.path.exists(VOICE_PATH), "Speaker WAV missing"

# ---------------- Models ----------------

embedding_model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
whisper_model = whisper.load_model("medium")
tts_model = TTS(model_name="tts_models/multilingual/multi-dataset/xtts_v2")

# ---------------- LLM (Hybrid RAG Logic) ----------------

OLLAMA_URL = "http://localhost:11434/api/generate"
LLAMA_MODEL = "llama3"

def generate_llm_response(query: str, context_chunks: list[str]) -> str:
    """
    Always generate response via LLM.
    - If context is sufficient → answer strictly from it.
    - If context is insufficient → fallback to pretrained knowledge.
    """

    context_block = "\n\n".join(f"- {c}" for c in context_chunks) or "None"

    prompt = f"""
You are a helpful AI assistant.

You are given:
1. A user question
2. Retrieved context from a knowledge base

Instructions:
- If the retrieved context contains enough information to answer the question,
  answer using ONLY that context.
- Do NOT add external knowledge when context is sufficient.
- If the context is missing, incomplete, or irrelevant,
  you may use your own general knowledge to answer helpfully.
- Be polite, clear, and well-structured.

User Question:
{query}

Retrieved Context:
{context_block}

Final Answer:
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": LLAMA_MODEL,
            "prompt": prompt.strip(),
            "stream": False
        }
    )

    return response.json()["response"].strip()

# ---------------- Vector DB (Persistent) ----------------

chroma_client = chromadb.Client(
    Settings(persist_directory="./chroma_db")
)

collection = chroma_client.get_or_create_collection("pdf_chunks")



# ---------------- Helpers ----------------

def clean_for_embedding(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s\-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_sentences(text: str, chunk_size=3, overlap=1):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    i = 0
    while i < len(sentences):
        chunk = " ".join(sentences[i:i + chunk_size])
        if len(chunk.split()) >= 20:
            chunks.append(chunk)
        i += chunk_size - overlap
    return chunks


def is_heading(line: str) -> bool:
    if len(line.split()) > 12:
        return False
    if line.endswith("."):
        return False
    if line.isupper() or line.istitle():
        return True
    if re.match(r"^\d+(\.\d+)*\s+[A-Za-z]", line):
        return True
    return False
# -------------------------------
# RAG Utilities (EXACT from standalone RAG)
# -------------------------------

def rag_clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def search_knowledge_base(query: str, top_k: int = 5):
    if not query.strip():
        return []

    query_embedding = embedding_model.encode(
        [rag_clean_text(query)]
    )

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    retrieved = []

    for meta, dist in zip(
        results["metadatas"][0],
        results["distances"][0]
    ):
        similarity = 1 - (dist / 2)

        retrieved.append({
            "text": meta["raw_text"],
            "page": meta["page"],
            "score": round(similarity, 3)
        })

    return retrieved


# ---------------- PDF Upload & Ingestion ----------------

@app.post("/upload-pdf")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files allowed")

    pdf_bytes = await file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    documents, metadatas, ids = [], [], []
    current_heading = None

    for page_no in range(len(doc)):
        lines = [l.strip() for l in doc[page_no].get_text().split("\n") if l.strip()]
        buffer = []

        for line in lines:
            if is_heading(line):
                current_heading = line
                buffer = []
                continue

            buffer.append(line)

            if line.endswith(".") or len(buffer) >= 3:
                para = " ".join(buffer)
                buffer = []

                if len(para.split()) < 30:
                    continue

                for chunk in chunk_sentences(para):
                    documents.append(clean_for_embedding(chunk))
                    metadatas.append({
                        "pdf": file.filename,
                        "page": page_no + 1,
                        "heading": current_heading,
                        "raw_text": chunk
                    })
                    ids.append(str(uuid.uuid4()))

    if not documents:
        return JSONResponse(status_code=400, content={"error": "No valid content found"})

    embeddings = embedding_model.encode(documents)

    collection.add(
        documents=documents,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
        ids=ids
    )

    return {"status": "ingested", "stored_chunks": len(documents)}

# ---------------- Audio Query ----------------

@app.post("/query")
async def query_audio(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".webm") as tmp:
        tmp.write(await file.read())
        audio_path = tmp.name

    try:
        result = whisper_model.transcribe(audio_path, task="translate")
        query_text = result.get("text", "").strip()
        print(f"query text: {query_text}")
    finally:
        os.remove(audio_path)

    if not query_text:
        return synthesize_audio(
            "I’m sorry, I couldn’t understand the question.",
            background_tasks
        )

    rag_results = search_knowledge_base(query_text, top_k=10)

    retrieved_chunks = [
        item["text"] for item in rag_results
    ]

    print("Retrieved Chunks:", rag_results)
    llm_answer = generate_llm_response(
        query=query_text,
        context_chunks=retrieved_chunks
    )
    print("LLM:", llm_answer)

    return synthesize_audio(llm_answer, background_tasks)

def clean_text_for_tts(text: str) -> str:
    # Remove bullet symbols at line starts
    text = re.sub(r"^[\*\-\•]\s*", "", text, flags=re.MULTILINE)

    # Remove markdown markers
    text = re.sub(r"(\*\*|__|\*|_|`)", "", text)

    # Remove numbered list artifacts (e.g., "1. ", "2) ")
    text = re.sub(r"\b\d+[\.\)]\s*", "", text)

    # Collapse repeated punctuation
    text = re.sub(r"[!?]{2,}", ".", text)
    text = re.sub(r"\.{2,}", ".", text)

    # Remove stray symbols
    text = re.sub(r"[•■►▶]", "", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# ---------------- TTS ----------------

def split_text_for_tts(text: str, max_chars=220):
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks, current = [], ""
    for s in sentences:
        if len(current) + len(s) <= max_chars:
            current += " " + s
        else:
            chunks.append(current.strip())
            current = s
    if current:
        chunks.append(current.strip())
    return chunks


def merge_wav_files(wavs, output):
    with wave.open(wavs[0], 'rb') as w:
        params = w.getparams()
        frames = w.readframes(w.getnframes())

    with wave.open(output, 'wb') as out:
        out.setparams(params)
        out.writeframes(frames)
        for f in wavs[1:]:
            with wave.open(f, 'rb') as wf:
                out.writeframes(wf.readframes(wf.getnframes()))


def synthesize_audio(text: str, background_tasks: BackgroundTasks):
    cleaned_text = clean_text_for_tts(text)
    chunks = split_text_for_tts(cleaned_text)

    wavs = []

    for i, chunk in enumerate(chunks):
        out = os.path.join(BASE_DIR, f"resp_{uuid.uuid4()}_{i}.wav")
        tts_model.tts_to_file(
            text=chunk,
            file_path=out,
            speaker_wav=VOICE_PATH,
            language="en"
        )
        wavs.append(out)

    if len(wavs) == 1:
        background_tasks.add_task(os.remove, wavs[0])
        return FileResponse(wavs[0], media_type="audio/wav")

    merged = os.path.join(BASE_DIR, f"resp_{uuid.uuid4()}_merged.wav")
    merge_wav_files(wavs, merged)

    for f in wavs:
        background_tasks.add_task(os.remove, f)
    background_tasks.add_task(os.remove, merged)

    return FileResponse(merged, media_type="audio/wav")

# ---------------- Health ----------------

@app.get("/health")
def health():
    return {"status": "ok"}
