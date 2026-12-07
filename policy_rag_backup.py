import os
import re

import chromadb

from chromadb.utils import embedding_functions


# =====================================================
# Task 4A
# Chunking
# =====================================================

def chunk_text(text, size=400, overlap=60):

    chunks = []

    step = size - overlap

    start = 0

    while start + overlap < len(text):

        chunks.append(
            text[start:start + size]
        )

        start += step

    return chunks


# =====================================================
# Load policy files and create chunks
# =====================================================

def load_policy_chunks():

    docs = []

    policy_folder = "data/policies"

    print("\nChunk counts:\n")

    for filename in sorted(os.listdir(policy_folder)):

        if not filename.endswith(".txt"):
            continue

        file_path = os.path.join(
            policy_folder,
            filename
        )

        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as f:

            text = f.read()

        chunks = chunk_text(text)

        print(
            f"{filename}: {len(chunks)}"
        )

        for idx, chunk in enumerate(chunks):

            docs.append(
                {
                    "id": f"{filename}_{idx}",
                    "source": filename,
                    "chunk": idx,
                    "text": chunk
                }
            )

    print()

    print(
        f"TOTAL CHUNKS: {len(docs)}"
    )

    return docs


# =====================================================
# Task 4B
# Create Chroma DB
# =====================================================

def create_vectorstore():

    docs = load_policy_chunks()

    embedding_fn = (
        embedding_functions.
        SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    )

    client = chromadb.Client()

    collection = client.create_collection(
        name="tataplay_policies",
        embedding_function=embedding_fn,
        metadata={
            "hnsw:space": "cosine"
        }
    )

    collection.add(
        ids=[
            d["id"]
            for d in docs
        ],

        documents=[
            d["text"]
            for d in docs
        ],

        metadatas=[
            {
                "source": d["source"],
                "chunk": d["chunk"]
            }
            for d in docs
        ]
    )

    print(
        "\nChroma collection created."
    )

    print(
        f"Stored {len(docs)} chunks."
    )

    return collection


# =====================================================
# Retrieval
# =====================================================

def retrieve(query, collection, k=3):

    results = collection.query(
        query_texts=[query],
        n_results=k
    )

    retrieved = []

    for metadata, doc, distance in zip(
        results["metadatas"][0],
        results["documents"][0],
        results["distances"][0]
    ):

        similarity = (
            1 - distance
        )

        retrieved.append(
            {
                "source":
                    metadata["source"],

                "chunk":
                    metadata["chunk"],

                "similarity":
                    similarity,

                "text":
                    doc
            }
        )

    return retrieved


# =====================================================
# Quick test query
# =====================================================

if __name__ == "__main__":

    collection = create_vectorstore()

    query = (
        "My recharge money was deducted "
        "but recharge failed."
    )

    results = retrieve(
        query,
        collection,
        k=3
    )

    print(
        "\nTop 3 Retrieval Results\n"
    )

    for i, item in enumerate(results, start=1):

        print(
            f"\nResult {i}"
        )

        print(
            f"Source      : {item['source']}"
        )

        print(
            f"Chunk       : {item['chunk']}"
        )

        print(
            f"Similarity  : {item['similarity']:.3f}"
        )

        print(
            "-" * 60
        )

        print(
            item["text"][:250]
        )

        print(
            "\n"
        )