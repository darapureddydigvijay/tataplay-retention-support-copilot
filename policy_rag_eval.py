import os
import re
import pandas as pd
import chromadb

from chromadb.utils import embedding_functions
import mock_llm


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
            "tataplay_policies_eval"
        )
    except:
        pass

    collection = client.create_collection(
        name="tataplay_policies_eval",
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
    query,
    collection,
    k=3
):

    results = collection.query(
        query_texts=[query],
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

                "chunk":
                meta["chunk"],

                "similarity":
                1 - dist,

                "text":
                doc
            }
        )

    return rows


# =====================================================
# Keyword Baseline
# =====================================================

def keyword_baseline(
    question,
    policy_texts
):

    words = (
        set(
            re.findall(
                r"[a-z]+",
                question.lower()
            )
        )
        - mock_llm.STOP
    )

    scores = {}

    for file_name, text in policy_texts.items():

        policy_words = set(
            re.findall(
                r"[a-z]+",
                text.lower()
            )
        )

        scores[file_name] = len(
            words & policy_words
        )

    winner = sorted(
        scores.items(),
        key=lambda x: (
            -x[1],
            x[0]
        )
    )[0]

    return winner[0]


# =====================================================
# Evaluation
# =====================================================

def evaluate(collection):

    eval_df = pd.read_csv(
        "data/raw/policy_eval.csv"
    )

    policy_texts = {}

    for filename in os.listdir(
        "data/policies"
    ):

        if filename.endswith(".txt"):

            with open(
                os.path.join(
                    "data/policies",
                    filename
                ),
                encoding="utf-8"
            ) as f:

                policy_texts[
                    filename
                ] = f.read()

    top1_hits = 0
    top3_hits = 0
    keyword_hits = 0

    answerable_sims = []
    unanswerable_sims = []

    rows = []

    for _, row in eval_df.iterrows():

        question = row["question"]

        expected_file = (
            row["expected_file"]
            if pd.notna(
                row["expected_file"]
            )
            else ""
        )

        retrieved = retrieve(
            question,
            collection,
            k=3
        )

        top1_source = (
            retrieved[0]["source"]
        )

        top1_similarity = (
            retrieved[0]["similarity"]
        )

        retrieved_sources = [
            r["source"]
            for r in retrieved
        ]

        if expected_file != "":

            if (
                top1_source
                == expected_file
            ):
                top1_hits += 1

            if (
                expected_file
                in retrieved_sources
            ):
                top3_hits += 1

            answerable_sims.append(
                top1_similarity
            )

            keyword_file = keyword_baseline(
                question,
                policy_texts
            )

            if keyword_file == expected_file:
                keyword_hits += 1

        else:

            unanswerable_sims.append(
                top1_similarity
            )

        rows.append(
            {
                "question":
                question,

                "expected_file":
                expected_file,

                "top1_source":
                top1_source,

                "top1_similarity":
                round(
                    top1_similarity,
                    3
                ),

                "hit_at_3":
                (
                    expected_file
                    in retrieved_sources
                    if expected_file
                    else ""
                )
            }
        )

    os.makedirs(
        "outputs",
        exist_ok=True
    )

    pd.DataFrame(rows).to_csv(
        "outputs/retrieval_eval.csv",
        index=False
    )

    print(
        "\n===== TASK 4C ====="
    )

    print(
        f"Top-1 Hits : {top1_hits}/12"
    )

    print(
        f"Top-3 Hits : {top3_hits}/12"
    )

    print(
        f"Keyword Baseline : {keyword_hits}/12"
    )

    print()

    print(
        "Answerable Similarity Range:"
    )

    print(
        round(
            min(answerable_sims),
            3
        ),
        "to",
        round(
            max(answerable_sims),
            3
        )
    )

    print()

    print(
        "Unanswerable Similarities:"
    )

    print(
        [
            round(v, 3)
            for v in unanswerable_sims
        ]
    )

    print(
        "\nSaved:"
    )

    print(
        "outputs/retrieval_eval.csv"
    )


# =====================================================
# Main
# =====================================================

if __name__ == "__main__":

    collection = create_vectorstore()

    evaluate(
        collection
    )