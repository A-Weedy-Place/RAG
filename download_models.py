"""
Download all required models automatically
"""
import os
from huggingface_hub import hf_hub_download

def download_llm():
    """Download Llama 3.2 1B GGUF model"""
    print("📥 Downloading LLM model (1.2 GB)...")
    print("This may take 5-10 minutes depending on your internet speed.")
    
    os.makedirs("models/llm", exist_ok=True)
    
    try:
        model_path = hf_hub_download(
            repo_id="lmstudio-community/Llama-3.2-1B-Instruct-GGUF",
            filename="Llama-3.2-1B-Instruct-Q4_K_M.gguf",
            local_dir="models/llm",
            local_dir_use_symlinks=False
        )
        print(f"✅ LLM downloaded to: {model_path}")
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nManual download:")
        print("1. Visit: https://huggingface.co/lmstudio-community/Llama-3.2-1B-Instruct-GGUF")
        print("2. Download: Llama-3.2-1B-Instruct-Q4_K_M.gguf")
        print("3. Place in: models/llm/")

def setup_directories():
    """Create necessary directories"""
    print("📁 Creating directories...")
    os.makedirs("models/llm", exist_ok=True)
    os.makedirs("models/embeddings", exist_ok=True)
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("vectorstore", exist_ok=True)
    print("✅ Directories created!")

if __name__ == "__main__":
    print("=" * 60)
    print("RAG Chatbot - Model Setup")
    print("=" * 60)
    print()
    
    setup_directories()
    print()
    download_llm()
    print()
    print("=" * 60)
    print("✅ Setup complete!")
    print("=" * 60)
    print()
    print("Next steps:")
    print("1. Place your documents in: data/raw/")
    print("2. Run: uvicorn app:app --reload")
    print("3. Open: http://localhost:8000")