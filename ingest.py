import config

from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

VECTORSTORE_PATH = Path("vectorstore/faiss_index")


DATA_PATH = Path("data")

def load_documents():

    print("Cargando documentos...")

    documents = []

    pdf_files = list(DATA_PATH.glob("*.pdf"))

    print(f"PDFs encontrados: {len(pdf_files)}")

    for pdf in pdf_files:

        print(f"  -> {pdf.name}")

        loader = PyPDFLoader(str(pdf))

        docs = loader.load()

        documents.extend(docs)

    print(f"Total de páginas cargadas: {len(documents)}")

    return documents


def split_documents(documents):

    print("Dividiendo documento...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(documents)

    print(f"Chunks creados: {len(chunks)}")

    return chunks


def create_embeddings():

    print("Inicializando embeddings...")

    return OpenAIEmbeddings(
        model="text-embedding-3-small"
    )


def create_vectorstore(chunks, embeddings):

    print("Construyendo índice FAISS...")

    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    VECTORSTORE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    vectorstore.save_local(
        str(VECTORSTORE_PATH)
    )

    print("Índice almacenado correctamente.")


def main():

    documents = load_documents()

    chunks = split_documents(documents)

    embeddings = create_embeddings()

    create_vectorstore(
        chunks,
        embeddings
    )

    print("\nProceso terminado correctamente.")


if __name__ == "__main__":
    main()