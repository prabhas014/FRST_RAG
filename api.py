import os
import shutil
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# Import pipeline functions
from rag_pipeline import (
    phase_1_ingestion, 
    optimize_query, 
    phase_2_retrieval, 
    rerank_chunks, 
    phase_3_generation
)

KB_DIR = "knowledge_base"
COLLECTION_NAME = "anti_gravity_rag"

app = FastAPI()

# Allow CORS for local React dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state for DB and index
collection = None
bm25_index = None
all_chunks = None

@app.on_event("startup")
def startup_event():
    global collection, bm25_index, all_chunks
    if not os.path.exists(KB_DIR):
        os.makedirs(KB_DIR)
    print("Loading knowledge base on startup...")
    collection, bm25_index, all_chunks = phase_1_ingestion(KB_DIR, COLLECTION_NAME)

class ChatRequest(BaseModel):
    query: str

@app.post("/api/chat")
def chat_endpoint(request: ChatRequest):
    global collection, bm25_index, all_chunks
    
    if not all_chunks:
        return {"answer": "Knowledge base is empty. Please upload some documents first.", "sources": []}
        
    try:
        optimized_query = optimize_query(request.query)
        hybrid_chunks = phase_2_retrieval(optimized_query, collection, bm25_index, all_chunks, top_k=10)
        reranked_chunks = rerank_chunks(request.query, hybrid_chunks, top_k=3)
        answer = phase_3_generation(request.query, reranked_chunks)
        
        return {
            "answer": answer,
            "sources": reranked_chunks
        }
    except Exception as e:
        return {"answer": f"Error during processing: {str(e)}", "sources": []}

@app.post("/api/upload")
async def upload_file(file: UploadFile = File(...)):
    global collection, bm25_index, all_chunks
    
    try:
        if not os.path.exists(KB_DIR):
            os.makedirs(KB_DIR)
            
        file_path = os.path.join(KB_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # Re-ingest
        print(f"Re-indexing knowledge base after uploading {file.filename}...")
        collection, bm25_index, all_chunks = phase_1_ingestion(KB_DIR, COLLECTION_NAME)
        
        return {"message": f"Successfully uploaded {file.filename} and re-indexed knowledge base."}
    except Exception as e:
        return {"message": f"Failed to upload or parse file: {str(e)}"}

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
