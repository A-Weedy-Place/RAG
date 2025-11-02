"""
RAG Chatbot API with Conversation Memory
FastAPI + FAISS + Llama 3.2 + LangChain
"""
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List, Dict
import os
import shutil
from datetime import datetime

# LangChain
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from llama_cpp import Llama

app = FastAPI(title="RAG Chatbot", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
embeddings = None
vectorstore = None
llm = None
chat_sessions = {}

CONFIG = {
    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
    "llm_path": "models/llm/Llama-3.2-1B-Instruct-Q4_K_M.gguf",
    "chunk_size": 500,
    "chunk_overlap": 50,
    "top_k": 3,
    "max_history": 10
}

class ChatRequest(BaseModel):
    session_id: str
    message: str

class ChatResponse(BaseModel):
    session_id: str
    bot_message: str
    sources: List[str]
    timestamp: str

@app.on_event("startup")
async def startup():
    global embeddings, llm, vectorstore
    print("Loading models...")
    embeddings = HuggingFaceEmbeddings(
        model_name=CONFIG["embedding_model"],
        model_kwargs={'device': 'cpu'},
        cache_folder="models/embeddings"
    )
    llm = Llama(
        model_path=CONFIG["llm_path"],
        n_ctx=2048,
        n_threads=8,
        verbose=False
    )
    if os.path.exists("vectorstore/faiss_index"):
        vectorstore = FAISS.load_local(
            "vectorstore/faiss_index",
            embeddings,
            allow_dangerous_deserialization=True
        )
    print("Ready!")

@app.get("/", response_class=HTMLResponse)
def home():
    return """<!DOCTYPE html>
<html><head><title>RAG Chatbot</title><style>
*{margin:0;padding:0;box-sizing:border-box}
body{font-family:Arial;background:linear-gradient(135deg,#667eea,#764ba2);min-height:100vh;padding:20px}
.container{max-width:1200px;margin:0 auto}
.header{background:white;padding:20px;border-radius:10px;margin-bottom:20px;text-align:center}
.header h1{color:#667eea}
.main{display:grid;grid-template-columns:1fr 2fr;gap:20px}
.card{background:white;padding:20px;border-radius:10px}
h2{color:#333;margin-bottom:15px}
.upload-area{border:2px dashed #667eea;padding:20px;text-align:center;border-radius:8px;cursor:pointer}
button{background:#667eea;color:white;border:none;padding:10px 20px;border-radius:5px;cursor:pointer;width:100%;margin-top:10px}
button:hover{background:#764ba2}
#chatBox{height:400px;overflow-y:auto;border:1px solid #ddd;padding:10px;border-radius:5px;margin-bottom:10px}
.message{margin:10px 0;padding:10px;border-radius:8px}
.user{background:#e3f2fd;text-align:right}
.bot{background:#f5f5f5}
input[type="text"]{width:100%;padding:10px;border:1px solid #ddd;border-radius:5px}
.sources{font-size:0.8em;color:#666;margin-top:5px}
</style></head><body>
<div class="container">
<div class="header"><h1>🤖 RAG Chatbot</h1><p>Upload documents and chat</p></div>
<div class="main">
<div class="card">
<h2>📁 Documents</h2>
<div class="upload-area" onclick="document.getElementById('file').click()">
Click to upload PDF/TXT
<input type="file" id="file" style="display:none" accept=".pdf,.txt">
</div>
<button onclick="uploadFile()">Upload</button>
<button onclick="ingestDocs()">Process</button>
<div id="status" style="margin-top:10px;color:green"></div>
</div>
<div class="card">
<h2>💬 Chat</h2>
<div id="chatBox"></div>
<input type="text" id="messageInput" placeholder="Ask a question..." onkeypress="if(event.key==='Enter')sendMessage()">
<button onclick="sendMessage()">Send</button>
<button onclick="newSession()" style="background:#ff6b6b">New Chat</button>
</div>
</div>
</div>
<script>
let sessionId='session_'+Math.random().toString(36).substr(2,9);
async function uploadFile(){
const f=document.getElementById('file');
if(!f.files[0])return;
const fd=new FormData();
fd.append('file',f.files[0]);
document.getElementById('status').textContent='Uploading...';
const r=await fetch('/upload',{method:'POST',body:fd});
const d=await r.json();
document.getElementById('status').textContent=d.message;
}
async function ingestDocs(){
document.getElementById('status').textContent='Processing...';
const r=await fetch('/ingest',{method:'POST'});
const d=await r.json();
document.getElementById('status').textContent=d.message;
}
async function sendMessage(){
const i=document.getElementById('messageInput');
const m=i.value.trim();
if(!m)return;
addMessage('user',m);
i.value='';
const r=await fetch('/chat',{
method:'POST',
headers:{'Content-Type':'application/json'},
body:JSON.stringify({session_id:sessionId,message:m})
});
const d=await r.json();
addMessage('bot',d.bot_message,d.sources);
}
function addMessage(role,text,sources=[]){
const cb=document.getElementById('chatBox');
const div=document.createElement('div');
div.className='message '+role;
div.innerHTML='<strong>'+(role==='user'?'You':'Bot')+':</strong> '+text;
if(sources.length>0){
div.innerHTML+='<div class="sources">📚 '+sources.join(', ')+'</div>';
}
cb.appendChild(div);
cb.scrollTop=cb.scrollHeight;
}
function newSession(){
sessionId='session_'+Math.random().toString(36).substr(2,9);
document.getElementById('chatBox').innerHTML='';
document.getElementById('status').textContent='New chat!';
}
</script>
</body></html>"""

@app.get("/health")
def health():
    return {"status": "healthy", "models_loaded": llm is not None}

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    if not file.filename.endswith(('.pdf', '.txt')):
        raise HTTPException(400, "Only PDF/TXT")
    os.makedirs("data/raw", exist_ok=True)
    path = f"data/raw/{file.filename}"
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)
    return {"message": f"Uploaded {file.filename}"}

@app.post("/ingest")
def ingest():
    global vectorstore
    if not os.path.exists("data/raw"):
        raise HTTPException(400, "No documents")
    files = [f for f in os.listdir("data/raw") if f.endswith(('.pdf', '.txt'))]
    if not files:
        raise HTTPException(400, "No files found")
    docs = []
    for filename in files:
        path = os.path.join("data/raw", filename)
        if filename.endswith('.pdf'):
            loader = PyPDFLoader(path)
        else:
            loader = TextLoader(path)
        docs.extend(loader.load())
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CONFIG["chunk_size"],
        chunk_overlap=CONFIG["chunk_overlap"]
    )
    chunks = splitter.split_documents(docs)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    os.makedirs("vectorstore", exist_ok=True)
    vectorstore.save_local("vectorstore/faiss_index")
    return {"message": f"Processed {len(files)} docs", "chunks": len(chunks)}

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    global chat_sessions
    if vectorstore is None:
        raise HTTPException(400, "No documents loaded")
    if request.session_id not in chat_sessions:
        chat_sessions[request.session_id] = []
    session = chat_sessions[request.session_id]
    session.append({"role": "user", "message": request.message})
    if len(session) > CONFIG["max_history"]:
        session = session[-CONFIG["max_history"]:]
        chat_sessions[request.session_id] = session
    docs = vectorstore.similarity_search(request.message, k=CONFIG["top_k"])
    context = "\n\n".join([doc.page_content for doc in docs])
    history = ""
    for msg in session[-6:]:
        if msg["role"] == "user":
            history += f"User: {msg['message']}\n"
        else:
            history += f"Bot: {msg['message']}\n"
    prompt = f"""Context: {context}

History: {history}

User: {request.message}
Bot:"""
    response = llm(prompt, max_tokens=256, temperature=0.7)
    bot_msg = response['choices'][0]['text'].strip()
    session.append({"role": "bot", "message": bot_msg})
    sources = [doc.metadata.get('source', 'Unknown') for doc in docs]
    return ChatResponse(
        session_id=request.session_id,
        bot_message=bot_msg,
        sources=sources,
        timestamp=datetime.now().isoformat()
    )

@app.delete("/clear")
def clear():
    global vectorstore, chat_sessions
    if os.path.exists("data/raw"):
        shutil.rmtree("data/raw")
    if os.path.exists("vectorstore"):
        shutil.rmtree("vectorstore")
    vectorstore = None
    chat_sessions = {}
    return {"message": "Cleared"}