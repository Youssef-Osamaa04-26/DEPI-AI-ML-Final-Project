# Data Source, Preprocessing, and EDA

**Owner:** Amr — Data Engineering  
**Project:** Customer Support RAG-Powered Intelligent Chatbot  
**Source dataset:** [Bitext Customer Support LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset)  
**EDA notebook:** [notebooks/01_eda.ipynb](../notebooks/01_eda.ipynb)

## 1. Dataset overview

The ingestion process loads the public Bitext customer-support dataset from Hugging Face using the `datasets` library:

```python
from datasets import load_dataset

dataset = load_dataset(
    "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
    split="train",
)
```

The loaded training split contains **26,872 records** and five fields:

| Field | Meaning |
|---|---|
| `instruction` | Customer question or request |
| `response` | Corresponding support answer |
| `category` | Broad support category |
| `intent` | Specific customer-support intent |
| `flags` | Dataset annotation flags |

The dataset is synthetic customer-support training data. Template placeholders such as `{{Order Number}}` and `{{Website URL}}` are retained as part of the source examples.

## 2. Preprocessing and FAQ construction

The pipeline is implemented in `src/ingestion.py`:

1. **Load:** Load the Hugging Face training split.
2. **Normalize text:** Decode HTML entities, remove HTML tags, collapse repeated whitespace, and trim leading/trailing whitespace.
3. **Filter incomplete records:** Skip records where the cleaned question or answer is empty.
4. **Deduplicate:** Remove exact question-and-answer pairs using case-insensitive comparison.
5. **Build FAQ documents:** Combine category, intent, question, and answer into a single searchable document.
6. **Preserve metadata:** Keep category, intent, flags, and the original record ID.
7. **Chunk and export:** Split long documents into overlapping chunks and save them as JSONL.

The cleaner does not lowercase the original question and answer text. Case-folding is used only when checking duplicate question-answer pairs.

Example FAQ document:

```text
Category: ORDER
Intent: cancel_order
Question: How can I cancel my order?
Answer: ...
```

## 3. Chunking strategy and output

The recorded ingestion run produced:

| Metric | Result |
|---|---:|
| Input records | 26,872 |
| FAQ documents created | 26,872 |
| Exact duplicate question-answer pairs removed | 0 |
| Chunks exported | **27,310** |

The current implementation uses **300 whitespace-separated words** per chunk and **50 words** of overlap. Chunk IDs follow the pattern `faq_<record_id>_<chunk_number>`.

> **Important implementation note:** The task brief requested approximately 300 tokens with 50-token overlap. The merged implementation currently counts words, not model tokens. Word counts and tokenizer token counts are not equivalent. This setting should be aligned with the retrieval model's tokenizer before final production evaluation to avoid embedding-time truncation.

Each JSONL line follows the shared `Chunk` structure from `src/interfaces.py`:

```json
{
  "chunk_id": "faq_00000_01",
  "text": "Category: ORDER Intent: cancel_order Question: ... Answer: ...",
  "source": "Bitext Customer Support Dataset",
  "metadata": {
    "category": "ORDER",
    "intent": "cancel_order",
    "flags": "B",
    "record_id": 0,
    "chunk_index": 1,
    "start_word": 0,
    "end_word": 49
  }
}
```

## 4. Exploratory Data Analysis

The executed `notebooks/01_eda.ipynb` contains dataset profiling, missing-value and duplicate checks, category and intent distributions, text-length analysis, and normalized question-pattern analysis.

### Dataset quality and structure

| Finding | Result |
|---|---:|
| Records | 26,872 |
| Categories | 11 |
| Intents | 27 |
| Missing values | 0 across all five columns |
| Exact duplicate rows | 0 |
| Duplicate question-answer pairs | 0 |

### Category distribution

*The packaged PNGs are clean re-renders of the executed notebook charts, created for documentation/presentation clarity. The underlying notebook remains the reproducible source of the analysis.*

**ACCOUNT** is the largest category with **5,986 records (22.3%)**. The notebook visualizes the ten most frequent categories.

![EDA category distribution](screenshots/eda_categories.png)

### Intent distribution

The dataset contains **27 distinct intents**. The most frequent intent is **`check_invoice`**, with **1,000 records**. The notebook visualizes the top 15 intents.

![EDA intent distribution](screenshots/eda_intents.png)

### Question and response lengths

| Statistic | Question | Response |
|---|---:|---:|
| Average length | 8.69 words | 104.79 words |
| Median length | 9 words | 90 words |
| 90th percentile | 12 words | 173 words |

![EDA text length summary](screenshots/eda_text_lengths.png)

After normalizing case, punctuation, and template placeholders, **1,247 normalized question patterns** repeat. The most frequent pattern appears 36 times: `is it possible to order from {placeholder}`.

### EDA conclusion

The source data has no missing values or exact duplicates in the inspected training split. Its topic coverage spans 11 categories and 27 intents. Customer questions are generally short, while answers are considerably longer, which supports preparing FAQ documents and chunking long content before embedding and retrieval.

## 5. Reproducibility

From the repository root in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install datasets pandas numpy matplotlib jupyter
python -m src.ingestion
```

Open `notebooks/01_eda.ipynb` in VS Code, select the `.venv` Python kernel, and run all cells to reproduce the analysis.

## 6. Project-level evaluation context

The latest team-shared 50-question fair-baseline result is recorded separately from the EDA metrics:

| Metric | RAG | Baseline |
|---|---:|---:|
| ROUGE-1 | 0.292 | 0.102 |
| ROUGE-2 | 0.129 | 0.023 |
| BLEU | 1.45 | 0.00 |
| Recall@2 | 0.96 | — |
| Approximate RAG response time | ~3 seconds | — |

These are end-to-end project evaluation results, not measurements produced by the data-engineering notebook. The detailed results are maintained in `docs/eval_results.csv`.

## 7. Data engineering deliverables

- `src/ingestion.py` — data loading, cleaning, FAQ construction, chunking, and JSONL export.
- `data/processed/chunks.jsonl` — 27,310 processed chunks from the recorded run.
- `notebooks/01_eda.ipynb` — reproducible exploratory data analysis.
- `docs/data.md` — source, preprocessing, chunking, and EDA documentation.
