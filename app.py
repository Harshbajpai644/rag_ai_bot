from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
import os



def clean_answer(docs):
    collected_text = []
    already_seen = set()

    for doc in docs:
        text = doc.page_content.strip()
        if text and text not in already_seen:
            already_seen.add(text)
            collected_text.append(text)

    final_text = " ".join(collected_text)
    return final_text[:1200]   

pdf_path = "data/notes.pdf"
loader = PyPDFLoader(pdf_path)
documents = loader.load()



splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
chunks = splitter.split_documents(documents)
print(f"Total chunks created: {len(chunks)}")


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


FAISS_PATH = "faiss_db"

if os.path.exists(FAISS_PATH):
    vectorstore = FAISS.load_local(
        FAISS_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )
    print("FAISS index loaded from disk")
else:
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(FAISS_PATH)
    print("FAISS index created and saved")

print("Vector database ready\n")


print("Chat started (type 'exit' to quit)\n")

while True:
    user_query = input("You: ").strip()

    if user_query.lower() in ["exit", "quit"]:
        print("Exiting chat. Bye!")
        break

    results = vectorstore.similarity_search(user_query, k=3)
    final_answer = clean_answer(results)

    print("\nAnswer:")
    print(final_answer)
    print("-" * 50)
