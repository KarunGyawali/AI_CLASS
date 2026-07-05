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
    chunk_size= 500,
    chunk_overlap= 100 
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
    You are an expert at retrieval. Use the following context to answer the user query.
    If the content is not present or not sufficient to answer the query, just say I don't know.
    context={context}
    query: {query}
    """,
    input_variables=['context','query']
)

# Conversation: Colleges Suggestion and Syllanbus Summarization
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
history=[]
while True:
    query=input("Student: ")
    if query.lower()=="exit":
        break
    relevant_chunks= retriever.invoke(query)
    context="\n\n".join(doc.page_content for doc in relevant_chunks)

    chain= prompt | llm
    response= chain.invoke({
        "context": context,
        "query": query
    })
    print(f"Bot: {response.content}")
    history.append(AIMessage(
        content=response.content
    ))

while True:
    user_input= input("Conversation:")
    history.append(HumanMessage(
        content=user_input
    ))
    if user_input.lower()=="exit":
        break
    response=llm.invoke(history)
    print("AI: ",response.content)
    history.append(AIMessage(
        content=response.content
    ))

#Quiz
prompt3=PromptTemplate(
    template="""
    You are a professional quiz taker. Use the following context to provide 10 question with 4 answers each.
    context={context}
    query: {query}
    """,
    input_variables=['context','query']
)

chain= prompt3 | llm
response= chain.invoke({
    "context": context,
    "query": query
})
print(f"Bot: {response.content}")





