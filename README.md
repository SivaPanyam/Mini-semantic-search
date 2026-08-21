Here is the comprehensive **`README.md`** file for your project, formatted with all technical details, architecture diagrams, mathematical equations, setup commands, and future roadmap items.

Create or replace **`README.md`** in your root directory (`mini-semantic-search/README.md`) with the following content:

````markdown
# Mini Semantic Vector Search Engine

A lightweight, zero-dependency vector search engine built in Python that ranks documents based on vector similarity rather than traditional keyword matching.

---

## Overview

Traditional search engines rely on exact keyword matching (e.g., searching for "automobile" won't match a document that only uses the word "car"). This project demonstrates the fundamentals of **semantic vector search**, where documents and queries are represented as numerical vectors in a high-dimensional space. By measuring geometric distance and orientation, the engine finds documents with similar contextual meaning regardless of exact word overlap.

For Day 1, this implementation uses synthetic 4D vectors to demonstrate vector space operations, normalization, cosine similarity calculations, and ranking algorithms.

---

## Architecture

The search engine processes queries through a multi-stage pipeline:

```text
                             User Query Vector
                                     │
                                     ▼
                          ┌─────────────────────┐
                          │  Query Vector Input │
                          │ [0.20,0.50,0.30,0.80]│
                          └──────────┬──────────┘
                                     │
                                     ▼
                          ┌─────────────────────┐
                          │ Similarity Engine   │
                          │ (src/similarity.py) │
                          └──────────┬──────────┘
                                     │
        ┌────────────────────────────┼────────────────────────────┐
        ▼                            ▼                            ▼
┌──────────────┐             ┌──────────────┐             ┌──────────────┐
│  Document 1  │             │  Document 2  │             │  Document N  │
│  Vector      │             │  Vector      │             │  Vector      │
└──────┬───────┘             └──────┬───────┘             └──────┬───────┘
       │                            │                            │
       └────────────────────────────┼────────────────────────────┘
                                     ▼
                          ┌─────────────────────┐
                          │ Rank Scores (Desc)  │
                          │   (src/search.py)   │
                          └──────────┬──────────┘
                                     │
                                     ▼
                          ┌─────────────────────┐
                          │ Top-k Results (k=3) │
                          └─────────────────────┘
```
````

---

## Mathematical Concepts

The core search metric used is **Cosine Similarity**, which measures the cosine of the angle between two $n$-dimensional vectors in a vector space.

$$\text{Cosine Similarity}(\mathbf{A}, \mathbf{B}) = \cos(\theta) = \frac{\mathbf{A} \cdot \mathbf{B}}{\Vert{}\mathbf{A}\Vert{} \Vert{}\mathbf{B}\Vert{}} = \frac{\sum_{i=1}^{n} A_i B_i}{\sqrt{\sum_{i=1}^{n} A_i^2} \sqrt{\sum_{i=1}^{n} B_i^2}}$$

### Components

1. **Dot Product ($\mathbf{A} \cdot \mathbf{B}$)**: Sum of element-wise products across dimensions.
2. **Magnitude / Euclidean Norm ($\Vert{}\mathbf{A}\Vert{}$)**: Square root of the sum of squared components, representing length.
3. **Score Range**:

- **`+1.0`**: Vectors point in identical directions (maximum semantic similarity).
- **`0.0`**: Vectors are orthogonal (completely unrelated).
- **`-1.0`**: Vectors point in opposite directions.

---

## Folder Structure

```text
vector-search-day1/
│
├── README.md                   # Project documentation & roadmap
├── requirements.txt            # Dependency configuration (pytest)
│
├── data/
│   └── documents.json          # 10 sample documents with 4D synthetic vectors
│
├── src/
│   ├── __init__.py             # Package marker
│   ├── vectors.py              # Document loader & JSON schema validator
│   ├── similarity.py           # Dot product, magnitude, & cosine math
│   ├── search.py              # Ranking, sorting, & top-k filter logic
│   └── main.py                # Application CLI entry point
│
└── tests/
    └── test_similarity.py     # Unit test suite covering math & edge cases

```

---

## Installation

### Prerequisites

- Python 3.10 or higher
- PowerShell or Terminal access

### Steps

1. **Clone or navigate to project directory**:

```bash
cd mini-semantic-search

```

2. **Set up virtual environment**:

```bash
python -m venv venv
# On Windows PowerShell:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

```

3. **Install dependencies**:

```bash
pip install -r requirements.txt

```

---

## Usage

Run the main engine from the project root:

```bash
python src/main.py

```

### Expected Console Output

```text
=================================
Mini Vector Search Engine
=================================

Query vector:
[0.20, 0.50, 0.30, 0.80]

Top 3 Results:

1. Introduction to Neural Networks
   Similarity: 1.000

2. Deep Learning Fundamentals
   Similarity: 0.999

3. Machine Learning Algorithms
   Similarity: 0.996

```

---

## Testing

Run the Pytest suite to execute unit tests covering edge cases and error handling:

```bash
python -m pytest

```

### Test Coverage

| Test Case                        | Description                                  | Expected Outcome       |
| -------------------------------- | -------------------------------------------- | ---------------------- |
| `test_identical_vectors`         | Identical vectors in same direction          | Score $= 1.0$          |
| `test_orthogonal_vectors`        | Perpendicular vectors                        | Score $= 0.0$          |
| `test_opposite_vectors`          | Vectors pointing in exact opposite direction | Score $= -1.0$         |
| `test_zero_vector`               | Vector magnitude is $0$ (`[0, 0, 0, 0]`)     | Raises `ValueError`    |
| `test_dimension_mismatch`        | Comparing 2D vector against 3D vector        | Raises `ValueError`    |
| `test_empty_vectors`             | Vector input is `[]`                         | Raises `ValueError`    |
| `test_top_k_larger_than_dataset` | Requesting $k=5$ on dataset of 2 items       | Returns 2 items safely |

---

## Limitations

- **Synthetic Embeddings**: Uses manually constructed 4D vectors rather than dense representations generated by ML models.
- **In-Memory Dataset**: Loads documents into memory from a flat JSON file.
- **Linear Search Complexity**: Uses brute-force linear scanning $O(N)$ across all documents, which does not scale to millions of entries.

---

## Future Improvements

- **Real Embedding Models**: Replace synthetic vectors with transformer embeddings using `sentence-transformers` or Google's Gemini Embedding API (`text-embedding-004`).
- **Vector Database Integration**: Implement Approximate Nearest Neighbor (ANN) index scaling using Qdrant, ChromaDB, or FAISS.
- **Metadata Filtering**: Support filtering documents by category, date, or tag prior to computing similarity.
- **REST API Endpoint**: Wrap search functionality in a FastAPI backend service.

---

## Technologies

- **Language**: Python 3.12
- **Testing**: Pytest 8.x
- **Storage**: JSON

```

```
