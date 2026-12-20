from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
import hashlib

documents = []

for file in Path('docs').glob('*.txt'):
    text = file.read_text(encoding='utf-8')

    documents.append(
        Document(
            page_content=text,
            metadata={'source': file.name}
        )
    )

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
    separators=["\n\n", "\n", ". ", " ", ""]
)
chunks = splitter.split_documents(documents)


def generate_ids(docs):
    ids = []
    for i, doc in enumerate(docs):
        h = hashlib.sha256()
        h.update(doc.metadata.get("source", "").encode("utf-8"))
        h.update(f":{i}:".encode("utf-8"))
        h.update(doc.page_content.encode("utf-8"))
        ids.append(h.hexdigest())
    return ids


ids = generate_ids(chunks)

embedding = HuggingFaceEmbeddings(
    model_name='sentence-transformers/all-MiniLM-L6-v2'
)

vectorstore = Chroma.from_documents(
    collection_name='knowledge-data',
    documents=chunks,
    embedding=embedding,
    persist_directory='./chroma_db',
    ids=ids,
    collection_metadata={'hnsw:space': 'cosine'}
)
print(f'Indexed {len(vectorstore)}')
