import dotenv
import os
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

dotenv.load_dotenv()

embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vectorstore = Chroma(
    collection_name='knowledge-data',
    persist_directory='./chroma_db',
    embedding_function=embedding
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)
prompt = ChatPromptTemplate.from_messages([
    ("system", '''You are an assistant answering questions
    using the provided context.
    Only use the context to answer.
    If the answer isn't in the context,
    say you don't know.'''),

    ("human", "Context: {context}\nQuestion: {question}")
])

llm = ChatOpenAI(
    model=os.getenv('MODEL_NAME'),
    base_url=os.getenv('BASE_URL'),
    api_key=os.getenv('GROQ_API_KEY'),
    temperature=0
)


def format_docs(docs):
    return '\n\n'.join(
        doc.page_content for doc in docs
    )


rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

while True:
    question = input("\nAsk something(or type exit): ")

    if question.lower() == "exit":
        break

    answer = rag_chain.invoke(question)

    print("\nAnswer:", answer)
