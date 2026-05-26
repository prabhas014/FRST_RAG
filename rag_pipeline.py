import os
import glob
import chromadb
from google import genai
from dotenv import load_dotenv
from pypdf import PdfReader
import docx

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

def phase_1_ingestion(directory_path: str, collection_name: str) -> chromadb.Collection:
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
    
    # 3. Create or get the vector database collection
    collection = db_client.get_or_create_collection(name=collection_name)
    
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
    
    print("[SUCCESS] Phase 1 Complete. Knowledge base vectorized and stored in ChromaDB!")
    return collection


# ==============================================================================
# PHASE 2: RETRIEVAL (Query -> Embedding -> Vector Search)
# ==============================================================================

def phase_2_retrieval(query: str, collection: chromadb.Collection, top_k: int = 2) -> list[str]:
    print(f"\n[PHASE 2] Initiating Retrieval for query: '{query}'...")
    
    # 1. Embed the user's question into the SAME vector space as the documents
    query_embedding = get_embedding(query)
    
    # 2. Perform Cosine Similarity vector search in ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    
    retrieved_chunks = results['documents'][0]
    print(f"[INFO] Retrieved {len(retrieved_chunks)} semantically relevant chunks from the database.")
    return retrieved_chunks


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
    collection = phase_1_ingestion(KB_DIR, COLLECTION_NAME)
    
    # --- Interactive Loop ---
    print("\n" + "="*60)
    print("Interactive RAG System Ready!")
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
                
            retrieved_context = phase_2_retrieval(user_query, collection)
            answer = phase_3_generation(user_query, retrieved_context)
            print(f"\n[AI]:\n{answer}\n")
            
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\n[Error]: {e}\n")
