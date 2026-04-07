import shutil
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from langchain_community.document_loaders import PyPDFLoader, TextLoader

from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_groq import ChatGroq

from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS

from langchain.chains import ConversationalRetrievalChain

from langchain.memory import ConversationBufferMemory

load_dotenv()

app = FastAPI(title="RAG Application")

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

vector_store = None

# output_key="answer" tells memory to save only the answer (not source_documents) to history
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True, output_key="answer")


def load_document(file_path: str):
    """Load a PDF or .txt file and return a list of LangChain Document objects."""
    if file_path.endswith(".pdf"):
        loader = PyPDFLoader(file_path)       
    elif file_path.endswith(".txt"):
        loader = TextLoader(file_path, encoding="utf-8")  
    else:
        raise ValueError("Only .pdf and .txt files are supported.")
    return loader.load()


def build_vector_store(documents):
 
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    return FAISS.from_documents(chunks, embeddings)


def get_qa_chain(store):
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0) 

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=store.as_retriever(search_kwargs={"k": 3}),
        memory=memory,              
        return_source_documents=True,
    )
    return chain


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def home():
    """Serve the frontend HTML page."""
    return Path("static/index.html").read_text()


class QueryRequest(BaseModel):
    """Request body for POST /query."""
    question: str


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Save the uploaded file, index it into FAISS, and reset chat history."""
    global vector_store

    file_path = UPLOAD_DIR / file.filename
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    documents = load_document(str(file_path))
    vector_store = build_vector_store(documents)

    memory.clear()

    return {"message": f"'{file.filename}' uploaded and indexed successfully.", "pages": len(documents)}


@app.post("/query")
async def query_document(req: QueryRequest):
    """Answer a question using the indexed document and conversation history."""
    if vector_store is None:
        raise HTTPException(status_code=400, detail="No document uploaded yet. Please upload a document first.")

    chain = get_qa_chain(vector_store)

    result = chain.invoke({"question": req.question})

    sources = [
        {"content": doc.page_content[:300], "metadata": doc.metadata}
        for doc in result.get("source_documents", [])
    ]

    return {"answer": result["answer"], "sources": sources}


@app.delete("/history")
async def clear_history():
    """Wipe the conversation memory — useful for starting a fresh chat."""
    memory.clear()
    return {"message": "Conversation history cleared."}
