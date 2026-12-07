import os
import re

import pandas as pd
import chromadb

from chromadb.utils import embedding_functions

from llm_client import call_llm


# =====================================================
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
# Load Chunks
# =====================================================

def load_policy_chunks():

    docs = []

    for filename in sorted(
        os.listdir("data/policies")
    ):

        if not filename.endswith(".txt"):
            continue

        filepath = os.path.join(
            "data/policies",
            filename
        )

        with open(
            filepath,
            "r",
            encoding="utf-8"
        ) as f:

            text = f.read()

        chunks = chunk_text(text)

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

def create_vectorstore():

    docs = load_policy_chunks()

    embedding_fn = (
        embedding_functions.
        SentenceTransformerEmbeddingFunction(
            model_name="all-MiniLM-L6-v2"
        )
    )

    client = chromadb.Client()

    try:
        client.delete_collection(
            "tataplay_policies_qa"
        )
    except:
        pass

    collection = client.create_collection(
        name="tataplay_policies_qa",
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
                d["source"],

                "chunk":
                d["chunk"]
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

    result = collection.query(
        query_texts=[question],
        n_results=k
    )

    rows = []

    for meta, doc, dist in zip(
        result["metadatas"][0],
        result["documents"][0],
        result["distances"][0]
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
# Grounded Answer
# =====================================================

THRESHOLD = 0.32


def answer(
    question,
    collection
):

    retrieved = retrieve(
        question,
        collection,
        k=3
    )

    best_similarity = (
        retrieved[0]["similarity"]
    )

    if best_similarity < THRESHOLD:

        return (
            "I don't have enough information to answer that.",
            retrieved
        )

    context_parts = []

    for item in retrieved:

        context_parts.append(
            f"[{item['source']}]\n"
            f"{item['text']}"
        )

    context = "\n\n".join(
        context_parts
    )

    messages = [

        {
            "role": "system",

            "content":
            (
                "POLICY ASSISTANT. "
                "Answer using only "
                "the context below. "
                "If the answer is not "
                "in the context, say "
                "'I don't have enough "
                "information to answer "
                "that.'"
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

    response = call_llm(
        messages
    )

    return (
        response,
        retrieved
    )


# =====================================================
# Ungrounded Answer
# =====================================================

def answer_ungrounded(
    question
):

    messages = [

        {
            "role": "system",

            "content":
            "POLICY ASSISTANT. "
            "Answer the question."
        },

        {
            "role": "user",

            "content":
            question
        }
    ]

    return call_llm(
        messages
    )


# =====================================================
# Evaluation
# =====================================================

def evaluate():

    collection = create_vectorstore()

    eval_df = pd.read_csv(
        "data/raw/policy_eval.csv"
    )

    rows = []

    fact_hits = 0
    fallback_hits = 0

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

        grounded_answer, retrieved = (
            answer(
                question,
                collection
            )
        )

        ungrounded_answer = (
            answer_ungrounded(
                question
            )
        )

        top1_source = (
            retrieved[0]["source"]
        )

        top1_similarity = round(
            retrieved[0][
                "similarity"
            ],
            3
        )

        hit_at_3 = (
            expected_file
            in
            [
                r["source"]
                for r in retrieved
            ]
            if expected_file
            else ""
        )

        if expected_fact:

            if (
                expected_fact
                in grounded_answer
            ):
                fact_hits += 1

        else:

            if (
                grounded_answer
                ==
                "I don't have enough information to answer that."
            ):
                fallback_hits += 1

        rows.append(
            {
                "question":
                question,

                "expected_file":
                expected_file,

                "top1_source":
                top1_source,

                "top1_similarity":
                top1_similarity,

                "hit_at_3":
                hit_at_3,

                "grounded_answer":
                grounded_answer,

                "ungrounded_answer":
                ungrounded_answer
            }
        )

    os.makedirs(
        "outputs",
        exist_ok=True
    )

    pd.DataFrame(rows).to_csv(
        "outputs/rag_eval.csv",
        index=False
    )

    print(
        "\n===== TASK 4D ====="
    )

    print(
        f"Fact Hits: {fact_hits}/12"
    )

    print(
        f"Fallback Hits: {fallback_hits}/4"
    )

    print()

    print(
        "Saved:"
    )

    print(
        "outputs/rag_eval.csv"
    )


# =====================================================
# Main
# =====================================================

if __name__ == "__main__":

    evaluate()