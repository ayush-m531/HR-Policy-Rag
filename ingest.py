"""
ingest.py
Reads HR policy PDFs, splits them into chunks, embeds them with MiniLM
and stores them in a persistent Chroma database (chroma_db).
Each file is chunked separately. Every chunk keeps its source file name
and the page number where the chunk starts.

Splitting order: sub-topic heading (1. 2. 3. ...) -> new line -> space -> character.
Small sub-topics are merged together until the chunk reaches CHUNK_SIZE.
"""

import os
import shutil
from glob import glob

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# ---------------- Settings ----------------
DATA_DIR = "data"                 # folder where the PDFs are kept
DB_DIR = "chroma_db"              # persistent Chroma database folder
COLLECTION_NAME = "hr_policies"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 400
CHUNK_OVERLAP = 50

# Separators in priority order (regex):
# 1. a new line followed by a sub-topic heading like "2. Casual Leave"
# 2. new line   3. space   4. single character (last option)
SEPARATORS = [
    r"\n(?=\d{1,2}\.\s+[A-Z])",
    r"\n",
    r" ",
    "",
]


def reset_db():
    """Delete the old chroma_db so re-running ingest.py doesn't create duplicate chunks."""
    if os.path.exists(DB_DIR):
        shutil.rmtree(DB_DIR)
        print(f"Old database '{DB_DIR}' deleted.")


def load_pdfs():
    """Load every PDF in DATA_DIR. Returns {file_name: [page documents]}."""
    pdf_paths = sorted(glob(os.path.join(DATA_DIR, "*.pdf")))
    files = {}
    for path in pdf_paths:
        files[os.path.basename(path)] = PyPDFLoader(path).load()
    return files


def chunk_file(file_name, pages, splitter):
    """
    Chunk ONE file at a time (files are never mixed).
    Pages of the file are joined into one text so a chunk can continue
    across a page break; we remember where each page starts so we can
    find the start page of every chunk.
    """
    text = ""
    page_starts = []                  # character position where each page begins
    for page in pages:
        page_starts.append(len(text))
        text += page.page_content + "\n"

    chunks = splitter.create_documents([text], metadatas=[{"source": file_name}])

    for chunk in chunks:
        start = chunk.metadata.get("start_index", 0)
        page_no = 1
        for i, page_start in enumerate(page_starts):
            if start >= page_start:
                page_no = i + 1       # 1-based page number
        chunk.metadata["page"] = page_no

    return chunks


def main():
    # 1. Clear old database
    reset_db()

    # 2. Load documents
    files = load_pdfs()
    total_pages = sum(len(pages) for pages in files.values())
    print(f"Number of documents: {len(files)} PDF files ({total_pages} pages)")
    if not files:
        print(f"No PDFs found in '{DATA_DIR}/'. Put the policy PDFs there and run again.")
        return

    # 3. Splitter: sub-topic -> new line -> space -> character
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=SEPARATORS,
        is_separator_regex=True,
        keep_separator="start",       # heading stays at the start of its chunk
        add_start_index=True,         # needed to find the start page
    )

    # 4. Chunk each file separately
    all_chunks = []
    for file_name, pages in files.items():
        chunks = chunk_file(file_name, pages, splitter)
        print(f"  {file_name}: {len(chunks)} chunks")
        all_chunks.extend(chunks)
    print(f"Number of chunks created: {len(all_chunks)}")

    # 5. Embed with MiniLM and store in persistent Chroma DB
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    Chroma.from_documents(
        documents=all_chunks,
        embedding=embeddings,
        persist_directory=DB_DIR,
        collection_name=COLLECTION_NAME,
    )
    print(f"Stored {len(all_chunks)} chunks in '{DB_DIR}' (collection: {COLLECTION_NAME})")

    # 6. Print all chunks
    print("\n" + "=" * 70 + "\nALL CHUNKS\n" + "=" * 70)
    for i, chunk in enumerate(all_chunks, start=1):
        print(f"\n--- Chunk {i} | source: {chunk.metadata['source']} "
              f"| start page: {chunk.metadata['page']} "
              f"| length: {len(chunk.page_content)} ---")
        print(chunk.page_content)


if __name__ == "__main__":
    main()