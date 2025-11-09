# chatbot_pdf_google_genai.py

import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import Chroma
# RetrievalQA lives in langchain_classic in this environment
from langchain_classic.chains.retrieval_qa.base import RetrievalQA
# Use core prompt template
from langchain_core.prompts import PromptTemplate
# Document loader from langchain_community
from langchain_community.document_loaders import PyPDFLoader
# Text splitter package in this environment
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")  # store your Google API key here

# Load PDF
loader = PyPDFLoader("Ankon-CV.pdf")
documents = loader.load()

# Split PDF into chunks
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
docs = text_splitter.split_documents(documents)

# Create embeddings
embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001", google_api_key=GOOGLE_API_KEY)

# Create or load local vector store (Chroma) and persist it for reuse
PERSIST_DIR = "chroma_db"
if os.path.isdir(PERSIST_DIR) and len(os.listdir(PERSIST_DIR)) > 0:
    # Load existing persisted Chroma DB
    vector_store = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)
else:
    # Create a new Chroma DB and persist it to disk
    vector_store = Chroma.from_documents(docs, embeddings, persist_directory=PERSIST_DIR)
    # chromadb may persist automatically when configured with a persist_directory,
    # but attempt to flush/persist explicitly if the client exposes that API.
    try:
        client = getattr(vector_store, "_client", None)
        if client is not None and hasattr(client, "persist"):
            client.persist()
    except Exception:
        # Non-fatal: persistence may be automatic depending on chromadb version
        pass

retriever = vector_store.as_retriever(search_kwargs={"k": 3})

# Setup Google Generative AI LLM
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=GOOGLE_API_KEY, temperature=0)

# Optional prompt template
prompt_template = PromptTemplate(
    input_variables=["context", "question"],
    template="Answer the question based on the following context:\n{context}\n\nQuestion: {question}\nAnswer:"
)

# Create Retrieval QA chain
qa = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff",
    return_source_documents=False
)

# Chat loop
print("PDF Chatbot (type 'exit' to quit)")
while True:
    query = input("\nYou: ")
    if query.lower() in ["exit", "quit"]:
        break
    answer = qa.run(query)
    print(f"Bot: {answer}")
