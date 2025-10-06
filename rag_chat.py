# rag_chat.py
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from transformers import AutoTokenizer, AutoModelForCausalLM

def main():
    vectordb = Chroma(persist_directory="./chroma_store",
                      embedding_function=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"))
    retriever = vectordb.as_retriever(search_kwargs={"k": 4})

    # Load the Hugging Face model and tokenizer
    model_name = "facebook/blenderbot-1B-distill"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)

    print("RAG Chat — type 'exit' or 'quit' to stop.")
    while True:
        q = input("\nYou> ").strip()
        if not q:
            continue
        if q.lower() in ("exit", "quit"):
            break

        # Generate a response using the model
        inputs = tokenizer(q, return_tensors="pt")
        outputs = model.generate(**inputs, max_new_tokens=200,use_cache=False)  # Disable cache
        answer = tokenizer.decode(outputs[0], skip_special_tokens=True)

        print(f"\nBot> {answer}\n")

        # Print sources with short snippet and metadata
        print("Sources:")
        for i, doc in enumerate(retriever.get_relevant_documents(q), start=1):
            src = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page")
            snippet = doc.page_content.strip().replace("\n", " ")
            print(f"  {i}. {src}" + (f" (page {page})" if page else ""))
            print("     >", snippet[:300] + ("..." if len(snippet) > 300 else ""))
        print("-" * 50)

if __name__ == "__main__":
    main()
