from langchain_community.vectorstores import Chroma
from langchain_chroma import Chroma  
from langchain_huggingface import HuggingFaceEmbeddings
from dotenv import load_dotenv
load_dotenv()
from langchain_core.documents import Document

docs=[Document(page_content="The cat sits outside", metadata={"source": "1"}),
      Document(page_content="the cat was playing with a ball", metadata={"source": "2"}),
      Document(page_content="the cat is sleeping", metadata={"source": "3"})]

embedding_model=HuggingFaceEmbeddings()

vectorstore=Chroma.from_documents(documents=docs, 
                                  embedding=embedding_model, 
                                  collection_name="my_collection",
                                  persist_directory="chroma_db")

result=vectorstore.similarity_search("who is playing with the ball?", k=2)
# result=vectorstore.max_marginal_relevance_search("who is playing with the ball?", k=2)


for r in result:
    print(r.page_content)
    print(r.metadata)
retriver=vectorstore.as_retriever()
docs=retriver.invoke("what is the cat doing?")

for d in docs:
    print(d.page_content)
    print(d.metadata)

