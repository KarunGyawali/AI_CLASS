#Mini-Hackathon
from dotenv import load_dotenv
load_dotenv()

from langchain_groq import ChatGroq
llm= ChatGroq(model_name= "llama-3.3-70B-versatile")

# Step-1: PDF Loading
from langchain_community.document_loaders import PyPDFLoader
loader = PyPDFLoader("Colleges.pdf")
document= loader.load()

# Step-2: Chunking
from langchain_text_splitters import RecursiveCharacterTextSplitter
text_splitter= RecursiveCharacterTextSplitter(
    chunk_size= 5,
    chunk_overlap= 0 
)
docs= text_splitter.split_documents(document)
print(len(docs))

# Step-3: Embedding
from langchain_huggingface import HuggingFaceEmbeddings
model= HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Step-4: Store
from langchain_chroma import Chroma
vectorstore= Chroma.from_documents(
    documents=docs,
    embedding=model,
    collection_name="My_data_records"
)

# Step-5: Retriever
retriever= vectorstore.as_retriever(search_kwargs={"k": 5})


# Step-6: Prompt
from langchain_core.prompts import PromptTemplate
prompt=PromptTemplate(
    template="""
    You are an expert at retrieval. Use the following context to answer the user query about Colleges and their structure.
    If the content is not present or not sufficient to answer the query, just say I don't know.
    context={context}
    query: {query}
    """,
    input_variables=['context','query']
)


for i in range(10):
    query=input("Student: ")
    relevant_chunks= retriever.invoke(query)
    context="\n\n".join(doc.page_content for doc in relevant_chunks)

    chain= prompt | llm
    response= chain.invoke({
        "context": context,
        "query": query
    })
    print(f"Bot: {response.content}")



