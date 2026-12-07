import os
import pandas as pd
import chromadb

from chromadb.utils import embedding_functions

from llm_client import call_llm


# =====================================================
# Chunking
# =====================================================

def chunk_text(
    text,
    size,
    overlap
):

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
# Load Chunks
# =====================================================

def load_chunks(
    chunk_size,
    overlap
):

    docs = []

    for filename in sorted(
        os.listdir("data/policies")
    ):

        if not filename.endswith(".txt"):
            continue

        path = os.path.join(
            "data/policies",
            filename
        )

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as f:

            text = f.read()

        chunks = chunk_text(
            text,
            chunk_size,
            overlap
        )

        for idx, chunk in enumerate(chunks):

            docs.append(
                {
                    "id":
                    f"{filename}_{idx}",

                    "source":
                    filename,

                    "chunk":
                    idx,

                    "text":
                    chunk
                }
            )

    return docs


# =====================================================
# Chroma
# =====================================================

def build_collection(
    docs,
    collection_name
):

    embedding_fn = (
        embedding_functions.
        SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    )

    client = chromadb.Client()

    try:
        client.delete_collection(
            collection_name
        )
    except:
        pass

    collection = client.create_collection(
        name=collection_name,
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
                "source":
                d["source"]
            }
            for d in docs
        ]
    )

    return collection


# =====================================================
# Retrieve
# =====================================================

def retrieve(
    question,
    collection,
    k=3
):

    results = collection.query(
        query_texts=[question],
        n_results=k
    )

    rows = []

    for meta, doc, dist in zip(
        results["metadatas"][0],
        results["documents"][0],
        results["distances"][0]
    ):

        rows.append(
            {
                "source":
                meta["source"],

                "similarity":
                1 - dist,

                "text":
                doc
            }
        )

    return rows


# =====================================================
# Evaluate Config
# =====================================================

THRESHOLD = 0.32


def evaluate_config(
    chunk_size,
    overlap,
    collection_name
):

    docs = load_chunks(
        chunk_size,
        overlap
    )

    collection = build_collection(
        docs,
        collection_name
    )

    eval_df = pd.read_csv(
        "data/raw/policy_eval.csv"
    )

    fact_hits = 0

    retrieval_hits = 0

    total_answerable = 0

    for _, row in eval_df.iterrows():

        question = row["question"]

        expected_file = (
            row["expected_file"]
            if pd.notna(
                row["expected_file"]
            )
            else ""
        )

        expected_fact = (
            row["expected_fact"]
            if pd.notna(
                row["expected_fact"]
            )
            else ""
        )

        if not expected_file:
            continue

        total_answerable += 1

        retrieved = retrieve(
            question,
            collection,
            k=3
        )

        if (
            expected_file
            in
            [
                r["source"]
                for r in retrieved
            ]
        ):
            retrieval_hits += 1

        best_similarity = (
            retrieved[0]["similarity"]
        )

        if best_similarity < THRESHOLD:
            continue

        context = "\n\n".join(
            [
                r["text"]
                for r in retrieved
            ]
        )

        messages = [

            {
                "role": "system",

                "content":
                (
                    "POLICY ASSISTANT. "
                    "Answer only from "
                    "the supplied context."
                )
            },

            {
                "role": "user",

                "content":
                (
                    f"CONTEXT:\n{context}\n\n"
                    f"QUESTION:\n{question}"
                )
            }
        ]

        answer = call_llm(
            messages
        )

        if expected_fact in answer:
            fact_hits += 1

    return {
        "chunk_count":
        len(docs),

        "retrieval_hits":
        retrieval_hits,

        "fact_hits":
        fact_hits,

        "total":
        total_answerable
    }


# =====================================================
# Main
# =====================================================

if __name__ == "__main__":

    print(
        "\n===== TASK 4E =====\n"
    )

    config_a = evaluate_config(
        400,
        60,
        "rag_400_60"
    )

    config_b = evaluate_config(
        200,
        30,
        "rag_200_30"
    )

    print(
        "Chunk Size 400 / Overlap 60"
    )

    print(
        f"Chunks: "
        f"{config_a['chunk_count']}"
    )

    print(
        f"Retrieval Hits: "
        f"{config_a['retrieval_hits']}/12"
    )

    print(
        f"Fact Hits: "
        f"{config_a['fact_hits']}/12"
    )

    print()

    print(
        "Chunk Size 200 / Overlap 30"
    )

    print(
        f"Chunks: "
        f"{config_b['chunk_count']}"
    )

    print(
        f"Retrieval Hits: "
        f"{config_b['retrieval_hits']}/12"
    )

    print(
        f"Fact Hits: "
        f"{config_b['fact_hits']}/12"
    )