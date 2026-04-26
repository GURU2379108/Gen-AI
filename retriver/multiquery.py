from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_openai import ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings

# 1. Initialize LLM
llm = ChatOpenAI(
    temperature=0,
    model="gpt-4o-mini"   # or any available model
)

# 2. Load embedding model
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 3. Load vector DB
vectorstore = Chroma(
    persist_directory="chroma_db2",
    embedding_function=embedding
)

retriever = vectorstore.as_retriever()

# 4. Create MultiQuery Retriever
multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever=retriever,
    llm=llm
)

# 5. Query
query = "What are the applications of AI in healthcare?"

docs = multi_query_retriever.get_relevant_documents(query)

# 6. Print results
for i, doc in enumerate(docs):
    print(f"\n--- Document {i+1} ---")
    print(doc.page_content)