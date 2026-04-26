from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter, TokenTextSplitter, RecursiveCharacterTextSplitter

file_path = r"C:\Users\hp\Desktop\Gen AI\RAG\documents\Linear Regression Algorithm.pdf"

data = PyPDFLoader(file_path)

# splitter= CharacterTextSplitter(separator="",chunk_size=1000, chunk_overlap=1)
doc = data.load()
# chunks=splitter.split_documents(doc)
# print(len(chunks))
'''
splitter= TokenTextSplitter(chunk_size=1000, chunk_overlap=1)
chunks=splitter.split_documents(doc)
print(chunks[11].page_content)'''

splitter= RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=1)
chunks=splitter.split_documents(doc)
print(chunks[6].page_content)