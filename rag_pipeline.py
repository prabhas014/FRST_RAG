import os
import glob
import chromadb
from google import genai
from dotenv import load_dotenv
from pypdf import PdfReader
import docx
from rank_bm25 import BM25Okapi

# Load environment variables from .env file
load_dotenv()

# ==============================================================================
# SETUP & INITIALIZATION
# ==============================================================================

# Initialize the Gemini Client 
# (Requires GEMINI_API_KEY to be set in your environment variables)
try:
    client = genai.Client()
except Exception as e:
    print(f"Error: Failed to initialize GenAI client: {e}")
    print("Please ensure you have set the GEMINI_API_KEY environment variable.")
    exit(1)

# Initialize a local ChromaDB instance (Zero-Configuration, ephemeral)
# If you want it to save data to disk, use: chromadb.PersistentClient(path="./rag_db")
db_client = chromadb.Client()

def get_embedding(text: str) -> list[float]:
    """Helper function to get vector embeddings from Gemini."""
    response = client.models.embed_content(
        model='gemini-embedding-2',
        contents=text
    )
    # The API returns a list of embeddings. We take the first (and only) one.
    return response.embeddings[0].values


# ==============================================================================
# PHASE 1: INGESTION (Chunking / Loading -> Embeddings -> DB)
# ==============================================================================

def extract_text_from_pdf(filepath: str) -> str:
    text = ""
    try:
        reader = PdfReader(filepath)
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text += extracted + "\n"
    except Exception as e:
        print(f"Error reading PDF {filepath}: {e}")
    return text

def extract_text_from_docx(filepath: str) -> str:
    text = ""
    try:
        doc = docx.Document(filepath)
        for para in doc.paragraphs:
            text += para.text + "\n"
    except Exception as e:
        print(f"Error reading DOCX {filepath}: {e}")
    return text

def extract_text_from_txt(filepath: str) -> str:
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        print(f"Error reading TXT {filepath}: {e}")
        return ""

def phase_1_ingestion(directory_path: str, collection_name: str):
    print(f"\n[PHASE 1] Initiating Ingestion from directory: {directory_path}...")
    
    # 1. Load documents from directory
    all_chunks = []
    
    if not os.path.exists(directory_path):
        os.makedirs(directory_path)
        print(f"[INFO] Created directory {directory_path}. Please add files to it.")
    
    filepaths = []
    filepaths.extend(glob.glob(os.path.join(directory_path, '*.txt')))
    filepaths.extend(glob.glob(os.path.join(directory_path, '*.pdf')))
    filepaths.extend(glob.glob(os.path.join(directory_path, '*.docx')))
    
    if not filepaths:
        print(f"[WARNING] No supported files found in {directory_path}")
        
    for filepath in filepaths:
        print(f"[INFO] Processing file: {filepath}")
        ext = os.path.splitext(filepath)[1].lower()
        if ext == '.pdf':
            text = extract_text_from_pdf(filepath)
        elif ext == '.docx':
            text = extract_text_from_docx(filepath)
        else:
            text = extract_text_from_txt(filepath)
            
        # 2. Chunking
        file_chunks = [chunk.strip() for chunk in text.split('\n\n') if chunk.strip()]
        all_chunks.extend(file_chunks)
    
    # 3. Create or get the vector database collection (Explicitly use Cosine Similarity)
    collection = db_client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )
    
    if not all_chunks:
        print("[WARNING] No content to vectorize.")
        return collection
        
    print(f"[INFO] Chunked documents into {len(all_chunks)} total pieces. Generating embeddings...")
    
    # 4. Generate embeddings for each chunk and store them
    embeddings = []
    ids = []
    
    for i, chunk in enumerate(all_chunks):
        embeddings.append(get_embedding(chunk))
        ids.append(f"chunk_{i}") # Chroma requires a unique ID for every chunk
        
    # Delete existing entries with the same IDs to avoid duplicate errors on rerun
    try:
        collection.delete(ids=ids)
    except Exception:
        pass
        
    collection.add(
        documents=all_chunks,
        embeddings=embeddings,
        ids=ids
    )
    
    # 5. Build BM25 Index for Hybrid Search
    print("[INFO] Building BM25 sparse index...")
    tokenized_chunks = [chunk.lower().split() for chunk in all_chunks]
    bm25 = BM25Okapi(tokenized_chunks)
    
    print("[SUCCESS] Phase 1 Complete. Knowledge base vectorized and stored in ChromaDB and BM25!")
    return collection, bm25, all_chunks


# ==============================================================================
# PHASE 2: RETRIEVAL (Query -> Embedding -> Vector Search)
# ==============================================================================

# ==============================================================================
# PHASE 1.5: QUERY OPTIMIZATION
# ==============================================================================

def optimize_query(query: str) -> str:
    print("\n[PHASE 1.5] Optimizing Query...")
    prompt = f"Optimize this search query to improve retrieval from a vector database. Extract keywords, synonyms, and core concepts. Do not answer the query. Query: {query}"
    try:
        response = client.models.generate_content(
            model='gemini-3.1-flash-lite',
            contents=prompt,
            config=genai.types.GenerateContentConfig(temperature=0.3)
        )
        optimized = response.text.strip()
        print(f"[INFO] Optimized Query: {optimized}")
        return optimized
    except Exception as e:
        print(f"[WARNING] Query optimization failed: {e}. Using original query.")
        return query


# ==============================================================================
# PHASE 2: RETRIEVAL (Hybrid Search: Dense + Sparse + RRF)
# ==============================================================================

def phase_2_retrieval(query: str, collection: chromadb.Collection, bm25: BM25Okapi, all_chunks: list[str], top_k: int = 10) -> list[str]:
    print(f"\n[PHASE 2] Initiating Hybrid Retrieval...")
    
    # 1. Cosine Similarity Search (Dense)
    query_embedding = get_embedding(query)
    n_docs = min(len(all_chunks), 50)
    dense_results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_docs
    )
    
    dense_chunks = dense_results['documents'][0]
    dense_ranks = {chunk: rank for rank, chunk in enumerate(dense_chunks)}
    
    # 2. Keyword Search (Sparse BM25)
    tokenized_query = query.lower().split()
    bm25_scores = bm25.get_scores(tokenized_query)
    sparse_ranked_indices = sorted(range(len(bm25_scores)), key=lambda i: bm25_scores[i], reverse=True)
    sparse_ranks = {all_chunks[i]: rank for rank, i in enumerate(sparse_ranked_indices[:n_docs])}
    
    # 3. Reciprocal Rank Fusion (RRF)
    k = 60
    rrf_scores = {}
    
    for chunk in all_chunks:
        dense_score = 1.0 / (k + dense_ranks.get(chunk, n_docs)) if chunk in dense_ranks else 0.0
        sparse_score = 1.0 / (k + sparse_ranks.get(chunk, n_docs)) if chunk in sparse_ranks else 0.0
        if dense_score > 0 or sparse_score > 0:
            rrf_scores[chunk] = dense_score + sparse_score
            
    hybrid_ranked_chunks = sorted(rrf_scores.keys(), key=lambda chunk: rrf_scores[chunk], reverse=True)
    retrieved = hybrid_ranked_chunks[:top_k]
    
    print(f"[INFO] Retrieved top {len(retrieved)} chunks via Hybrid Search.")
    return retrieved


# ==============================================================================
# PHASE 2.5: RE-RANKING (Zero-Shot LLM Scoring)
# ==============================================================================

def rerank_chunks(query: str, chunks: list[str], top_k: int = 3) -> list[str]:
    print(f"\n[PHASE 2.5] Initiating LLM Zero-Shot Re-ranking...")
    if not chunks:
        return []
        
    prompt = f"Given the user query: '{query}', rate the relevance of the following text chunks on a scale of 0 to 10. Only return the ratings as a comma-separated list of numbers (e.g., 8, 2, 9, 0). Do not include any other text.\n\n"
    for i, chunk in enumerate(chunks):
        prompt += f"Chunk {i+1}:\n{chunk}\n\n"
        
    try:
        response = client.models.generate_content(
            model='gemini-3.1-flash-lite',
            contents=prompt,
            config=genai.types.GenerateContentConfig(temperature=0.1)
        )
        scores_str = response.text.replace(' ', '').replace('\\n', '').strip().split(',')
        scores = []
        for s in scores_str:
            try:
                scores.append(float(s))
            except:
                pass
                
        if len(scores) != len(chunks):
            print(f"[WARNING] Re-ranker returned {len(scores)} scores for {len(chunks)} chunks. Skipping re-rank.")
            return chunks[:top_k]
            
        chunk_scores = list(zip(chunks, scores))
        chunk_scores.sort(key=lambda x: x[1], reverse=True)
        print(f"[INFO] Re-ranker scores: {[score for _, score in chunk_scores]}")
        
        best_chunks = [chunk for chunk, score in chunk_scores if score >= 3.0][:top_k]
        if not best_chunks:
            best_chunks = [chunk_scores[0][0]]
            
        print(f"[INFO] Filtered down to {len(best_chunks)} highly relevant chunks.")
        return best_chunks
    except Exception as e:
        print(f"[WARNING] Re-ranking failed: {e}. Using unranked chunks.")
        return chunks[:top_k]


# ==============================================================================
# PHASE 3: GENERATION (Context + Query -> LLM generation with Guardrails)
# ==============================================================================

def phase_3_generation(query: str, retrieved_context: list[str]) -> str:
    print("\n[PHASE 3] Initiating Generation...")
    
    # 1. Combine the retrieved chunks into a single readable context string
    context_str = "\n\n---\n\n".join(retrieved_context)
    
    # 2. The Rock-solid Zero-Hallucination Guardrail Prompt
    system_prompt = """
You are a highly precise, reliable, and strictly factual answering assistant. 
You will be provided with context from a verified knowledge base.
Your core directive is to answer the user's query STRICTLY and ONLY using the provided context.

RULES:
1. If the answer is present in the context, formulate a clear and concise response based ONLY on that context.
2. If the answer is NOT present in the context, you MUST gracefully fail by responding exactly with:
   "I do not have enough information in my knowledge base to answer this query."
3. Do NOT hallucinate. Do NOT use outside knowledge. Do NOT guess or infer beyond what is explicitly stated.
"""

    prompt = f"""
CONTEXT:
{context_str}

USER QUERY:
{query}
"""

    # 3. Call the LLM to generate the final response
    response = client.models.generate_content(
        model='gemini-3.1-flash-lite',
        contents=prompt,
        config=genai.types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=0.1 # Very low temperature to prevent creative hallucinations
        )
    )
    
    print("[SUCCESS] Phase 3 Complete.")
    return response.text


# ==============================================================================
# FLIGHT PLAN EXECUTION
# ==============================================================================

if __name__ == "__main__":
    KB_DIR = "knowledge_base"
    COLLECTION_NAME = "anti_gravity_rag"
    
    if not os.path.exists(KB_DIR):
        os.makedirs(KB_DIR)
        print(f"Created directory: {KB_DIR}")
        print("Please place your .txt, .pdf, or .docx files in this directory and run the script again.")
        exit(1)
        
    # --- Execute Phase 1 ---
    collection, bm25_index, all_chunks = phase_1_ingestion(KB_DIR, COLLECTION_NAME)
    
    # --- Interactive Loop ---
    print("\n" + "="*60)
    print("Advanced RAG System Ready!")
    print("Type 'exit' or 'quit' to stop.")
    print("="*60)
    
    while True:
        try:
            user_query = input("\n[You]: ")
            if user_query.lower() in ['exit', 'quit']:
                print("Exiting...")
                break
                
            if not user_query.strip():
                continue
                
            # Pipeline Flow
            optimized_query = optimize_query(user_query)
            hybrid_chunks = phase_2_retrieval(optimized_query, collection, bm25_index, all_chunks, top_k=10)
            reranked_chunks = rerank_chunks(user_query, hybrid_chunks, top_k=3)
            answer = phase_3_generation(user_query, reranked_chunks)
            
            print(f"\n[AI]:\n{answer}\n")
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\n[Error]: {e}\n")
