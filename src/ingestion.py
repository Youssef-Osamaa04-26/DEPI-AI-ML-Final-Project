
import json
import re
import html
from pathlib import Path

from datasets import load_dataset
from src.interfaces import Chunk


# Dataset configuration
DATASET_NAME = (
    "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
)

OUTPUT_PATH = "data/processed/chunks.jsonl"
SOURCE_NAME = "Bitext Customer Support Dataset"


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

def load_data(dataset_name=DATASET_NAME, split="train"):
    """Download and load the customer support dataset."""

    dataset = load_dataset(dataset_name, split=split)

    print(f"Loaded {len(dataset)} records.")

    return dataset


# --------------------------------------------------
# 2. CLEAN TEXT
# --------------------------------------------------

def clean_text(text):
    """Remove HTML, decode entities and normalize whitespace."""

    if text is None:
        return ""

    text = str(text)

    # Decode HTML entities such as &amp;
    text = html.unescape(text)

    # Remove HTML tags
    text = re.sub(r"<[^>]*>", " ", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# --------------------------------------------------
# 3. BUILD FAQ DOCUMENTS
# --------------------------------------------------

def build_documents(dataset):
    """Combine customer questions and answers into documents."""

    documents = []
    seen = set()

    for record_id, row in enumerate(dataset):

        question = clean_text(row.get("instruction"))
        response = clean_text(row.get("response"))

        category = clean_text(row.get("category")) or "Unknown"
        intent = clean_text(row.get("intent")) or "Unknown"
        flags = clean_text(row.get("flags"))

        # Skip incomplete records
        if not question or not response:
            continue

        # Remove exact duplicate question-answer pairs
        duplicate_key = (
            question.casefold(),
            response.casefold()
        )

        if duplicate_key in seen:
            continue

        seen.add(duplicate_key)

        # Build an FAQ-style document
        document_text = (
            f"Category: {category}\n"
            f"Intent: {intent}\n"
            f"Question: {question}\n"
            f"Answer: {response}"
        )

        documents.append({
            "text": document_text,
            "source": SOURCE_NAME,
            "metadata": {
                "category": category,
                "intent": intent,
                "flags": flags,
                "record_id": record_id
            }
        })

    print(f"Created {len(documents)} unique FAQ documents.")

    return documents


# --------------------------------------------------
# 4. CHUNK DOCUMENTS
# --------------------------------------------------

def chunk_documents(documents, chunk_size=300, overlap=50):
    """Split documents into smaller overlapping chunks.

    Uses whitespace-separated words as an approximate
    token count, without requiring a heavyweight tokenizer.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size.")

    chunks: list[Chunk] = []

    for document_index, document in enumerate(documents):

        words = document["text"].split()

        if not words:
            continue

        metadata = document.get("metadata", {})

        record_id = metadata.get("record_id", document_index)

        start = 0
        chunk_number = 1

        while start < len(words):

            end = min(start + chunk_size, len(words))

            chunk_text = " ".join(words[start:end])

            chunk_metadata = dict(metadata)
            chunk_metadata.update({
                "chunk_index": chunk_number,
                "start_word": start,
                "end_word": end
            })

            chunk: Chunk = {
                "chunk_id": f"faq_{record_id:05d}_{chunk_number:02d}",
                "text": chunk_text,
                "source": document["source"],
                "metadata": chunk_metadata
            }

            chunks.append(chunk)

            if end == len(words):
                break

            # Move forward while keeping the overlap
            start = end - overlap
            chunk_number += 1

    print(f"Created {len(chunks)} chunks.")

    return chunks


# --------------------------------------------------
# 5. SAVE CHUNKS
# --------------------------------------------------

def save_chunks(chunks, output_path=OUTPUT_PATH):
    """Save chunks as JSON Lines (one JSON object per line)."""

    path = Path(output_path)

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:

        for chunk in chunks:
            file.write(
                json.dumps(chunk, ensure_ascii=False) + "\n"
            )

    print(f"Saved {len(chunks)} chunks to {path}.")


# --------------------------------------------------
# 6. MAIN PIPELINE
# --------------------------------------------------

def main():

    print("Starting customer support data ingestion...\n")

    dataset = load_data()

    documents = build_documents(dataset)

    chunks = chunk_documents(
        documents,
        chunk_size=300,
        overlap=50
    )

    save_chunks(chunks)

    print("\nData ingestion completed successfully!")

    if chunks:
        print("\nFirst generated chunk:")
        print(json.dumps(chunks[0], indent=4, ensure_ascii=False))


if __name__ == "__main__":
    main()
