from dotenv import load_dotenv
load_dotenv()

# 🔹 Imports
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

# 🔹 1. Embedding Model (LOCKED)
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 🔹 2. Load Vector DB
vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model,
    collection_name="my_collection"
)

print("*" * 20)
print("📦 Total documents in DB:", vectorstore._collection.count())

# 🔹 3. Retriever (simple + reliable)
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}
)

# 🔹 4. LLM (Gemini)
llm = ChatGoogleGenerativeAI(
    model="gemini-pro",
    temperature=0
)
# 🔹 5. Prompt (balanced)
prompt = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question based on the context below. "
     "If partial information is available, answer as much as possible. "
     "If no relevant info, say 'I don't know'."),
    ("human", "{question}\n\nContext:\n{context}")
])

print("Enter 0 to exit")

# 🔹 6. Chat Loop
while True:
    query = input("\nEnter your question: ")

    if query == "0":
        print("Exiting...")
        break

    # 🔍 Retrieve docs
    docs = retriever.invoke(query)

    print(f"\n[DEBUG] Retrieved {len(docs)} documents")

    if not docs:
        print("\nAnswer: I don't know")
        continue

    # 🔍 Debug preview
    for i, d in enumerate(docs[:2]):
        print(f"\n--- Doc {i+1} Preview ---")
        print(d.page_content[:200])

    # 🧠 Build context
    context = "\n\n".join([doc.page_content for doc in docs])

    # 🧠 Prompt formatting
    final_prompt = prompt.format_prompt(
        question=query,
        context=context
    ).to_messages()

    # 🤖 LLM call
    response = llm.invoke(final_prompt)

    print("\n✅ Answer:")
    print(response.content)