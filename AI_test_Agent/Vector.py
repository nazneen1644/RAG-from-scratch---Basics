from langchain_ollama import OllamaEmbeddings
// converts text into vector embeddings
from langchain_chroma import Chroma
//stores and retrieves vectors
from langchain_core.documents import Document
// Structures urs docs
import os
// checks dorectories and files
import pandas as pd

// loading ur data
df = pd.read_csv("./realistic_restaurant_reviews.csv")
// Creating embeddings
embeddings  = OllamaEmbeddings(model="mxbai-embed-large")


// Creating a persisten vector DB
db_location = "./chroma_langchain_db"
add_documents = not os.path.exists(db_location)

if add_documents:
    documents = []
    ids = []
// converting csv rows to docs
    for i, row in df.iterrows():
       
        document = Document(page_content= row["Title"] +" " + row["Review"], metadata={"rating": row['Rating'], "date": row['Date']}, id = str(i))
        documents.append(document)
        ids.append(str(i))
//store everthing n chroma
vector_store = Chroma(
    collection_name="restaurant_reviews",
    embedding_function=embeddings,
    persist_directory=db_location,
    
)

if add_documents:
    vector_store.add_documents(documents, ids=ids)
// Creating retriever
retriever = vector_store.as_retriever(
   
    search_kwargs={"k": 10}

)
