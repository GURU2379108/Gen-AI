# Change from langchain.document_loaders to langchain_community.document_loaders
from langchain_community.document_loaders import PyPDFLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

# from langchain_community.document_loaders import PyMuPDFLoader

# loader = PyMuPDFLoader(r"C:\Users\hp\Desktop\AI\Gen AI\RAG\documents\DeepLearning.pdf")
# documents = loader.load()

from langchain_community.document_loaders import WebBaseLoader

loader = WebBaseLoader(r"https://www.deeplearningbook.org/contents/convnets.html")
documents = loader.load()

print("Total pages loaded:", len(documents))

# ✅ Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(documents)

print("Total chunks created:", len(chunks))

# ✅ Embedding (LOCK THIS)
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
# ✅ Create vector DB
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="chroma_db",
    collection_name="my_collection"
)

print("DB created successfully")
print("Stored documents:", vectorstore._collection.count())