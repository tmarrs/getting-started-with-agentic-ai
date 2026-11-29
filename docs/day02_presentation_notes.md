# Day 2: Embeddings and Semantic Search

**Presentation:** Getting Started with Agentic AI: A Developer's Guide to Building AI Agents

**Event:** Colorado Springs Open Source Users Group (CSOSUG), December 9, 2026

**Preparation date:** November 28, 2026 (calendar Day 4, instructional Day 2)

**Case study:** The Caffeinated Moose - Order Fulfillment

## 1. Presentation narrative: concepts versus vocabulary
**The Big Idea: We are relating concepts, not just
matching vocabulary.**

Embeddings make semantic relationships mathematically
measurable, enabling applications to retrieve relevant
business knowledge even when customers use different
terminology.

**Why it matters:** Customers should not need to know
the vocabulary of our business systems to find the
information they need.

**Lead with the business problem, not the technology.** Customers express the same intent in different words. How can software relate concepts rather than merely match vocabulary?

Example: a customer asks, “Can I send back the coffee I bought last week?” The policy uses the word “return,” not “send back.” A semantic search can retrieve that policy without an explicitly programmed synonym rule.

Key talking points:

- Traditional keyword search primarily matches vocabulary; semantic search finds related meanings. The approaches can complement one another.
- **Embeddings make semantic relationships mathematically measurable.**
- **We are relating concepts.** This was the breakthrough in the preparation session and should be the opening hook, not the conclusion.
- Not every AI capability requires generative AI.
- Embedding models make semantic relationships computable; vector indexes support scalable retrieval.

### Revised teaching sequence

1. Establish the business problem and show the customer question and relevant policy.
2. Introduce relating concepts versus matching vocabulary.
3. Explain why we need two models with different responsibilities.
4. Demonstrate embeddings using actual output from Ollama.
5. Show semantic similarity scores using the four-text experiment.
6. Persist business knowledge and vectors; introduce the vector index using familiar database indexing concepts.
7. Demonstrate semantic search with real customer questions.
8. Show imperfect rankings and out-of-domain retrieval.
9. Transition to RAG: give the generative model relevant business knowledge.

These are teaching beats, not a commitment to nine separate slides. Consolidate during slide development. Leave DDD out of the talk.

## 2. Two models, two responsibilities

| | Granite | Nomic |
|---|---|---|
| Model | `granite4:3b` | `nomic-embed-text:v1.5` |
| Purpose | Generate meaningful responses | Enable comparison of semantic meaning |
| Input | Text/messages | Text |
| Output | Generated language | Fixed-length numerical vector |
| Runtime | Ollama | Ollama |
| Endpoint | `/api/chat` | `/api/embed` |
| Local model size | 2.1 GB | 274 MB |
| Output dimensions | Not applicable | 768 in our configuration |

Both models learn semantic relationships during training; their training objectives and exposed outputs differ. Neither model is automatically retrained by our inference calls. Granite uses learned relationships to generate text; Nomic exposes vectors optimized for semantic comparison.

```mermaid
flowchart LR
    Q[Same input text] --> G[Granite: generative model]
    Q --> N[Nomic: embedding model]
    G --> A[Generated response]
    N --> V[768-dimensional vector]
```

### Tokenization versus embeddings (supporting material)

Tokenization identifies units of text, including words, word fragments and punctuation. Token IDs are vocabulary lookup keys, comparable to surrogate database keys. Numerical proximity between token IDs does not imply semantic similarity.

Both models use tokens and vectors internally. A text embedding is a numerical representation of the input's learned semantic characteristics. A typical embedding pipeline includes tokenization, initial token vectors, contextual processing and pooling/output processing to produce a single vector.

```mermaid
flowchart TD
    T[Input text] --> I[Token IDs]
    I --> E[Initial token vectors]
    E --> C[Contextual neural network processing]
    C --> P[Pooling and output processing]
    P --> V[Semantic text embedding]
```

Illustrative token IDs: Truck = 5210, Car = 17842, Bike = 5211. These are invented identifiers; adjacent IDs tell us nothing about related meaning. In contrast, semantic vectors can support comparison of truck/car/bike versus coffee/espresso/cappuccino. Any two-dimensional semantic cluster diagram is conceptual, not a projection of measured vectors.

Talking point: **Token IDs identify. Embedding vectors relate.** Keep internals brief and optional until the audience understands the business value.

## 3. Architectural responsibilities and memory analogy

| Component | Responsibility | Familiar analogy |
|---|---|---|
| Nomic | Transform text into vectors | Index-key/query transformation engine |
| MongoDB | Store and retrieve documents and vectors | Persistent searchable knowledge repository |
| Granite | Generate responses | Language processing and reasoning engine |
| RAG | Coordinate retrieval and generation | Application integration pattern |

Granite's trained knowledge is encoded in model weights, not a conventional cache. Its context window is temporary working context. MongoDB is persistent external knowledge. Nomic is not a database; RAG is not a database or a training technique.

Adding business policies populates the knowledge base, not the model. Neither Granite nor Nomic is retrained. RAG lets us supply current business knowledge without sending every policy in every prompt. This can reduce generative input tokens compared with sending the entire knowledge base, but embedding, retrieval and generation still incur computation. RAG is primarily about knowledge access and grounding, not guaranteed cost reduction.

## 4. Local deployment and reproducibility

- Intel MacBook Pro, existing `caffeinated-moose` Conda environment, Python 3.13.5.
- Docker only for infrastructure; no cloud or Kubernetes.
- Ollama image: `ollama/ollama:0.40.18`, localhost port 11434, existing persistent model volume.
- MongoDB image: `mongodb/mongodb-atlas-local:8.0.6`, localhost port 27017, healthy on this Mac. Includes MongoDB and search functionality.
- Existing LangChain/Ollama dependencies retained; added `pymongo==4.20.2`, transitive `dnspython==2.9.2`. Both environment files updated.
- Feature branch: `feature/embeddings-semantic-search`.

```mermaid
flowchart TD
    P[Python application: Conda / CLI] --> O
    P --> M
    subgraph Docker
        subgraph O[Ollama container: 11434]
            G[Granite]
            N[Nomic]
        end
        subgraph M[MongoDB container: 27017]
            D[Policies and embeddings]
            V[Vector search index]
        end
    end
```

### Compose provisioning

Changed existing `ollama-init` service to pull both models sequentially, failing if either pull fails:

```yaml
entrypoint: ["/bin/sh", "-c"]
command:
  - |
    ollama pull granite4:3b &&
    ollama pull nomic-embed-text:v1.5
```

Added MongoDB service and named volumes (`mongodb-data`, `mongodb-config`, `mongodb-search`) mounted at `/data/db`, `/data/configdb`, `/data/mongot` respectively. Localhost binding; no authentication for this fictional local demo. Not a production security configuration.

Validation commands:

```bash
docker compose config --quiet
docker compose up -d
docker compose logs ollama-init
docker ps -a
docker exec ollama ollama list
docker exec mongodb mongosh --quiet --eval 'db.runCommand({ping: 1})'
```

Both infrastructure containers healthy; init container exited 0. Granite and Nomic provisioned automatically. Qwen successfully removed. Granite and Nomic verified.

### MongoDB connectivity lesson

Initial host-side PyMongo connection using `mongodb://localhost:27017` failed. Direct connection worked:

```bash
python -c 'from pymongo import MongoClient; print(MongoClient("mongodb://127.0.0.1:27017/?directConnection=true", serverSelectionTimeoutMS=5000).admin.command("ping"))'
```

Likely replica-set discovery/internal Docker hostname issue; exact root cause not confirmed because original traceback was incomplete. The direct URI is verified for this local deployment. Do not generalize it to production replica-set configuration.

PyMongo is analogous to a JDBC/database driver; an ODM such as Beanie is closer to a higher-level mapping framework. Beanie is explicitly out of scope for this presentation.

## 5. Demonstration 1: Basic embeddings

Files: `demo02_embeddings/basic_embedding.py` and `demo02_embeddings/langchain_embedding.py`.

REST demonstration:

```bash
curl -s http://localhost:11434/api/embed \
  -H 'Content-Type: application/json' \
  -d '{"model":"nomic-embed-text:v1.5","input":"Customers may return unopened bags of coffee within 30 days."}' \
  | jq '{model, dimensions: (.embeddings[0] | length), sample: .embeddings[0][:5], total_duration_ms: (.total_duration / 1000000), load_duration_ms: (.load_duration / 1000000), prompt_eval_count}'
```

Actual REST result:

```json
{
  "model": "nomic-embed-text:v1.5",
  "dimensions": 768,
  "sample": [0.013399581, 0.05348281, -0.18260409, -0.024246585, 0.015615087],
  "total_duration_ms": 39.177707,
  "load_duration_ms": 1.051064,
  "prompt_eval_count": 15
}
```

Native Python example produced identical first five values and 768 dimensions, elapsed 38.33 ms. LangChain example confirmed working; exact output/timing not supplied. REST duration is server-reported; Python duration includes client/communication overhead. These are individual warm observations, not controlled benchmarks or proof of full-vector equality.

| Native Ollama | LangChain |
|---|---|
| `Client(host=...)` | `OllamaEmbeddings(model=..., base_url=...)` |
| `client.embed(model=..., input=text)` | `client.embed_documents([text])` |
| `response.embeddings[0]` | Returned list `[0]` |

LangChain separates `embed_documents()` for ingestion and `embed_query()` for retrieval. This supports models with distinct document/query processing. We used plain text in both; task-specific Nomic prefixes are a possible future evaluation, not part of the frozen implementation. The LangChain demonstration completed in 288.50 ms, producing 768-dimensional embeddings with the same first five vector values as the native Ollama demonstration.

## 6. Demonstration 2: Measuring Semantic Similarity

File renamed from `cosine_similarity.py` to `semantic_similarity.py` to emphasize the capability rather than the algorithm. Internal function remains `cosine_similarity()`.

```bash
python demo02_embeddings/semantic_similarity.py
```

Reference: Customers may return unopened bags of coffee within 30 days.

| Text | Actual cosine similarity |
|---|---:|
| Reference itself | 1.0000 |
| Can I send back the coffee I bought last week? | 0.7400 |
| How much does it cost to ship my order? | 0.3929 |
| The Denver Broncos lost yesterday. | 0.3783 |

```text
Original policy    1.0000  ████████████████████
Send back coffee   0.7400  ███████████████
Shipping cost      0.3929  ████████
Broncos loss       0.3783  ████████
```

This is the first payoff demonstration: no Granite, no database, no manually programmed synonym list. Nomic creates vectors; ordinary mathematics measures similarity. Call the output a similarity score, not a calibrated confidence/probability. The algorithm measures vector alignment; no trigonometry refresher is necessary. Raw cosine similarity ranges from -1 to 1. The sample implementation assumes nonzero vectors.

## 7. Demonstration 3: Business knowledge and ingestion

Shared source data: `caffeinated-moose/data/policies.json`. Six fictional policies with unique `policy_id`, `title`, `category`, `content` fields. One short document per policy; no chunking required.

| ID | Policy | Key terms |
|---|---|---|
| POL-001 | Return Policy | Unopened coffee, 30 days, original payment method |
| POL-002 | Shipping Policy | Ships within two business days; $5.99 standard; free standard at $50; expedited available |
| POL-003 | Order Cancellation | Cancel before shipment; full refund; otherwise return policy |
| POL-004 | Inventory Availability | Out-of-stock products cannot be ordered; notifications available |
| POL-005 | Damaged Merchandise | Report within seven days of delivery; replacement or full refund |
| POL-006 | Payment | Major credit/debit cards and PayPal; payment at order placement |

Validate JSON: `jq . data/policies.json`.

Database: `caffeinated_moose`; collection: `policies`; vector field: `embedding`; dimensions: 768.

```mermaid
flowchart LR
    F[policies.json] --> P[policy_ingestion.py]
    P --> N[Nomic via LangChain]
    N --> P
    P --> M[MongoDB: original documents plus vectors]
    M --> I[policy_vector_index]
```

### Refactoring and engineering discipline

The initial ingestion script put file loading, embedding generation, persistence and timing in one large `main()`. Applied Martin Fowler's Extract Function (Extract Method) refactoring as complexity warranted. The final orchestration reads like the business workflow:

```python
policies = load_policies()
embeddings = generate_embeddings(policies)
persist_policies(policies, embeddings)
```

`persist_policies()` also invokes `ensure_vector_index(collection)` after writes. Functions use type hints and Google-style docstrings (inside the function, immediately following the declaration). Comments explain non-obvious decisions. Docstrings are Python's Javadoc-like documentation mechanism; accessible through `__doc__` and `help()`.

Engineering details:

- Resolve file relative to `__file__`, not working directory.
- Context managers close files and MongoDB connections.
- Batch embedding generation.
- `zip(policies, embeddings, strict=True)` pairs corresponding values; tuple unpacking assigns each pair. Upfront length check prevents partial writes caused by count mismatch.
- Unique `policy_id` index and `replace_one(..., upsert=True)` support repeatable ingestion without duplicate records.
- No full synchronization/deletion handling, transactions, separate repository module or ODM.

```bash
python demo02_embeddings/policy_ingestion.py
```

Actual measurements before vector-index automation:

| Run | Documents | Dimensions | Elapsed |
|---|---:|---:|---:|
| First | 6 | 768 each | 571.55 ms |
| Second | 6 | 768 each | 341.54 ms |

These verify document-count repeatability, not comprehensive idempotency under every failure scenario.

### Automated vector index

We initially considered manual `mongosh` index creation for independent validation, then rejected it as unnecessary manual operations. Provision the index in code so cloning the repository does not require manual database configuration.

```python
index_model = SearchIndexModel(
    name="policy_vector_index",
    type="vectorSearch",
    definition={"fields": [{
        "type": "vector",
        "path": "embedding",
        "numDimensions": 768,
        "similarity": "cosine"
    }]}
)
collection.create_search_index(model=index_model)
```

`ensure_vector_index()` checks for existence, creates if missing, and polls `queryable` once per second with a 60-second polling deadline. It does not reconcile changed index definitions or guarantee immediate visibility of every document update. MongoDB indexes the existing embedding field; Nomic is not involved in index creation. Conventional database index analogy: optimize queries over a field, but here we search vectors by similarity rather than exact field values.

Actual automated ingestion results:

| Run | Documents | Index result | Elapsed |
|---|---:|---|---:|
| First | 6 | Created; ready | 1933.65 ms |
| Second | 6 | Already exists; ready | 566.63 ms |

## 8. Demonstration 4: Semantic search

File: `demo02_embeddings/semantic_search.py`. Focused functions: `generate_query_embedding()`, `search_policies()`, `display_results()`, `main()`.

```mermaid
flowchart LR
    Q[Customer question] --> N[Nomic: query embedding]
    N --> M[MongoDB vector search]
    M --> R[Ranked business policies and scores]
```

Search uses LangChain `embed_query()` and PyMongo aggregation. Key query:

```python
{"$vectorSearch": {
    "index": "policy_vector_index",
    "path": "embedding",
    "queryVector": embedding,
    "exact": True,
    "limit": limit
}}
```

`$project` returns policy metadata, content, and `$meta: vectorSearchScore`, excluding `_id` and embeddings. Execute with `collection.aggregate(pipeline)`. Exact nearest-neighbor search is appropriate for six documents; approximate search is deferred for larger datasets. Default top-K is three. MongoDB normalizes cosine scores to 0–1, so do not directly compare these numbers to raw cosine scores from the earlier demo.

```bash
python demo02_embeddings/semantic_search.py "Can I send back the coffee I bought last week?"
```

Actual results: POL-001 Return Policy 0.8836; POL-003 Order Cancellation 0.7985; POL-005 Damaged Merchandise 0.7937. Total 546.50 ms. No Granite invocation.

## 9. Validation results and limitations

| Customer question | Expected | Actual ranking (ID: score) | Expected rank | ms |
|---|---|---|---:|---:|
| Can I send back the coffee I bought last week? | POL-001 | 001: .8836; 003: .7985; 005: .7937 | 1 | 546.50 |
| Will I have to pay for delivery? | POL-002 | 005: .7943; 002: .7899; 003: .7744 | 2 | 113.38 |
| I've changed my mind about my purchase. | POL-003 | 003: .7602; 004: .7451; 001: .7360 | 1 | 105.73 |
| When will my favorite coffee be available again? | POL-004 | 001: .8334; 004: .8218; 005: .7568 | 2 | 126.71 |
| My package arrived crushed. | POL-005 | 005: .8015; 003: .7548; 001: .7458 | 1 | 121.33 |
| Can I use my Visa card? | POL-006 | 006: .7719; 001: .7105; 003: .7012 | 1 | 125.84 |
| Why did the Denver Broncos lose yesterday? | None | 005: .7060; 004: .6932; 003: .6907 | N/A | 96.79 |

- Top-1 hit rate: 4/6 (66.7%) in-domain cases.
- Top-3 hit rate: 6/6 (100%) in-domain cases. This is not precision or a production quality benchmark.
- Subsequent in-domain query times: approximately 106–127 ms; first query 546.50 ms. Fastest overall: 96.79 ms (negative test).
- Delivery question: correct policy missed first by .0044. Inventory question: correct policy missed first by .0116. Overlapping language may explain these rankings, but this was not experimentally isolated.
- Out-of-domain question returned three irrelevant policies. MongoDB did what we requested: retrieve nearest matches, not establish sufficient relevance.
- **Finding the closest match is not the same as finding a good match.** Similarity scores are not calibrated probabilities.
- Retrieving three candidates made the expected policy available in every in-domain test, but this does not guarantee that generation will use it correctly.
- No generative LLM calls in these semantic search tests.

Candidate slide: **Semantic Search Is Not Perfect**. Show both incorrect top rankings and the Broncos negative test (humorous result: Damaged Merchandise ranked first). Discuss retrieval quality, top-K, token efficiency and relevance guardrails. Do not tune away the imperfect results for the presentation.

### Key takeaways: Relating concepts, not just matching vocabulary

**The Big Idea: We are relating concepts, not just
matching vocabulary.**

- Embeddings make semantic relationships mathematically
  measurable.
- Embedding models and generative models serve different
  architectural responsibilities.
- Semantic search enables applications to retrieve
  relevant business knowledge without requiring
  customers to use predetermined terminology.
- Semantic similarity does not guarantee relevance.
  Retrieval quality must be validated.
- Semantic search retrieves knowledge; it does not
  generate answers.

**Why it matters:** We have established a reusable
architectural capability for accessing business
knowledge independently of the generative model.

**Engineering lesson:** Separation of concerns,
explicit responsibilities, reproducibility and
empirical validation remain fundamental to AI
architecture. AI engineering is still software
engineering.

**Architectural progression:** We can now retrieve
relevant business knowledge. Next, we will supply
that knowledge to the generative model through
Retrieval-Augmented Generation (RAG).

## 10. Transition to Day 3: RAG

```mermaid
flowchart TD
    Q[Customer question] --> N[Nomic: query embedding]
    N --> M[MongoDB: retrieve top policies]
    M --> P[Augmented prompt]
    Q --> P
    P --> G[Granite: generate response]
    G --> A[Customer answer]
```

Day 1: generate language. Day 2: retrieve knowledge. Day 3: combine both. RAG is an architectural solution to a knowledge-access problem, not a model-training solution.

Test the same customer questions in Day 3, particularly delivery and inventory (correct policy ranked second) and the Broncos question (no relevant policy). Observe whether Granite grounds its answers in supplied information and appropriately declines out-of-domain requests. These are planned experiments, not demonstrated results yet.

## 11. Engineering themes and frozen scope

- **AI engineering is still software engineering.**
- **A proof of concept is an excuse to reduce scope, not an excuse to abandon engineering discipline.**
- AI architecture is still based on core system design principles.
- Separation of concerns, cohesion, abstraction, contracts, validation, failure handling, repeatability, documentation and measurement are visible in the code.
- Good engineering does not require implementing every good engineering idea immediately.
- Name the demonstration after the capability, the function after the algorithm.
- Day 1 remains closed. Do not retrofit it. Do not retrofit the small early Day 2 examples either. Apply focused functions and docstrings when complexity warrants them.

### Deferred enhancements / future presentation fodder

Separate MongoDB access module, repository pattern, Beanie ODM (evaluate specialized vector search support), schema validation, robust synchronization/deletion handling, index lifecycle management, production security, failure/retry/transaction strategies, chunking, embedding model evaluation including task prefixes, document enrichment, hybrid search, reranking, relevance thresholds calibrated against evaluation data, approximate search and production performance/observability. No new implementation work for Day 2.

Future talk title (preserve, do not pursue now): **From Agentic AI Proof of Concept to Production-Grade Applications**.

## 12. Private coaching retrospective (speaker preparation, not a slide)

The initial explanation was confusing because it introduced tokens, vectors, semantic proximity and internal model mechanics without explaining where the application was going. The learner was developing a reasonable high-level mental model but the coach repeatedly corrected wording and minor technical nuances, interrupting progress. The key breakthrough was relating concepts rather than merely matching vocabulary, reinforced by actual similarity scores and business policy retrieval.

For the talk and subsequent preparation sessions:

- Business objective first; explicitly explain why a second model is needed and distinguish Nomic from Granite, MongoDB and RAG by purpose and output.
- Confirm conceptual understanding before refining terminology. Correct meaningful misconceptions, not every imperfect phrase.
- Move hands-on work earlier; use measured examples to support theory.
- Reserve natural mid-session/end-session checkpoints for deeper questions rather than getting stuck in upfront theory. Questions remain welcome.
- Preserve Martin Fowler-style extraction and documentation where helpful, without retrofitting completed or trivial examples.
- Maintain momentum toward December 9; Day 3 is a separate conversation, Day 4 a stretch goal for November 28.

## 13. Closure checklist

- [x] D2-01 Embedding fundamentals.
- [x] D2-02 Configure embedding model reproducibly.
- [x] D2-03 Basic embedding demo (REST, native Python, LangChain).
- [x] D2-04 Semantic similarity.
- [x] D2-05 Business policies.
- [x] D2-06 Vector storage, ingestion and automated index.
- [x] D2-07 Semantic search.
- [x] D2-08 Test and validate (six in-domain, one negative).
- [x] D2-09 Draft presentation notes (this file; user review pending).
- [x] D2-11 Retire Mighty Qwen: `docker exec ollama ollama rm qwen3:4b`; verify Granite and Nomic remain and Compose provisions only required models.
- [x] D2-10 Review diff, commit feature branch, push, PR, merge, close Day 2.

Suggested closure commands (execute locally, not performed here):

```bash
docker exec ollama ollama rm qwen3:4b
docker exec ollama ollama list
docker compose config --quiet
git status
git --no-pager diff
git diff --check
```

Notes compiled from the preparation conversation and user-reported execution results, not an independent inspection of the repository or a fresh execution of the examples. Architecture diagrams use Mermaid for convenient reuse in GitHub Markdown; final slides remain to be developed.
