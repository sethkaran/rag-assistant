# rag_build.py
import glob, os
from langchain.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import OpenAIEmbeddings
from langchain.vectorstores import Chroma
from dotenv import load_dotenv
from langchain.embeddings import HuggingFaceEmbeddings
import os

# load_dotenv()
# OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# print(f"OPENAI_API_KEY: {os.getenv('OPENAI_API_KEY')}")
def load_documents():
    docs = []
    # Load PDF pages (PyPDFLoader returns a Document per page)
    for path in glob.glob("docs/*.pdf"):
        loader = PyPDFLoader(path)
        pages = loader.load()
        for p in pages:
            # keep filename and page in metadata
            p.metadata["source"] = os.path.basename(path)
            # PyPDFLoader often already sets 'page' but ensure it's present
            if "page" not in p.metadata:
                p.metadata["page"] = None
            docs.append(p)

    # Load plain text files
    for path in glob.glob("docs/*.txt"):
        loader = TextLoader(path, encoding="utf-8")
        for d in loader.load():
            d.metadata["source"] = os.path.basename(path)
            docs.append(d)

    return docs

def build_index():
    docs = load_documents()
    if not docs:
        print("No docs found in docs/ — add .pdf or .txt files and re-run.")
        return

    # Chunk documents (semantic-ish chunks)
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    # Ensure each chunk keeps original source metadata
    # (split_documents preserves metadata in LangChain)
    print(f"Creating embeddings for {len(chunks)} chunks ...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2") 
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory="./chroma_store"
    )
    vectordb.persist()
    print(f"Indexed {len(chunks)} chunks from {len(docs)} source documents.")

if __name__ == "__main__":
    build_index()
