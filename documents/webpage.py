from langchain_community.document_loaders import WebBaseLoader

url= "https://www.realme.com/in/realme-7"
data= WebBaseLoader(url)
doc= data.load()
print(doc[0].page_content)