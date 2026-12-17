# Search Python functions with Milvus Lite

Run locally without an API key. The first run downloads the int8 weights. Compare the Milvus results to an exact cosine scan, then inspect the natural-language matches. The model uses last-token pooling and L2 normalization; only questions get instructions.

```bash
pip install "fastembed>=0.10.0" "onnxruntime>=1.23" "pymilvus[milvus-lite]" numpy
```

```python
import os
from tempfile import TemporaryDirectory

import numpy as np
from fastembed import TextEmbedding
from pymilvus import MilvusClient

# Instruction for natural-language questions only. Never prefix source text.
prefix = "Instruct: Given a code search query about a repository, retrieve the source code file that must be read or edited\nQuery:"
code = [
    "def window(xs, n): return [xs[i:i+n] for i in range(0, len(xs), n)]",
    "def flip(items): return items[::-1]",
    "def ordered_unique(xs): return list(dict.fromkeys(xs))",
    "def flatten(xss): return [x for xs in xss for x in xs]",
]
questions = [
    "Split a sequence into batches of four",
    "Reverse a list",
    "Remove duplicates without changing order",
    "Turn nested lists into a single list",
]
# Default: first run downloads ~1.1 GB. For offline runs set PAPR_MODEL_DIR
# to a local snapshot with the tokenizer, config and onnx/model_quantized.onnx.
local = os.getenv("PAPR_MODEL_DIR")
model = TextEmbedding(
    "papr-ai/papr-embed-code-1-0.6b-Q",
    **({"specific_model_path": local} if local else {}),
)
docs = np.stack(list(model.passage_embed(code)))
queries = np.stack(list(model.query_embed([prefix + text for text in questions])))
assert docs.shape == queries.shape == (4, 1024)
for vectors in (docs, queries):
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
expected = np.argmax(queries @ docs.T, axis=1).tolist()
found = []

with TemporaryDirectory() as folder:
    db = MilvusClient(uri=os.path.join(folder, "sample.db"))
    try:
        db.create_collection(collection_name="functions", dimension=docs.shape[1], metric_type="COSINE")
        db.insert(collection_name="functions", data=[
            {"id": i, "code": text, "vector": docs[i].tolist()}
            for i, text in enumerate(code)
        ])
        hits = db.search(collection_name="functions", data=queries.tolist(), limit=1)
        found = [row[0]["id"] for row in hits]
    finally:
        db.close()

for text, idx in zip(questions, found):
    print(text, "->", code[idx])
assert found == expected, (found, expected)
print("Top-1 agrees with exact cosine. Intended matches:", sum(i == j for i, j in enumerate(found)), "/ 4")
```
