# Day 3: Retrieval-Augmented Generation (RAG)

**Presentation:** Getting Started with Agentic AI: A Developer's Guide to Building AI Agents

**Event:** Colorado Springs Open Source Users Group (CSOSUG), December 9, 2026

**Preparation date:** November 28, 2026 (calendar Day 4, instructional Day 3)

**Case study:** The Caffeinated Moose - Order Fulfillment

## 1. Presentation narrative: Why RAG?
**The Big Idea: RAG supplies business knowledge
without retraining the model.**

RAG augments the prompt, not the model. By retrieving
relevant business knowledge and supplying it at
inference time, we can ground generated responses
in authoritative business information.

**Why it matters:** A pretrained LLM cannot be
assumed to know how our business operates. We need
to provide that knowledge without retraining the
model whenever our business policies change.

**Lead with the business problem, not the technology.** A pretrained LLM does not necessarily know how our business operates. We need to supply authoritative business knowledge when answering customer questions.

Use the shipping example exclusively to establish the value of RAG. The Return Policy examples serve a different teaching objective: reasoning, diagnosis, prompt engineering and regression testing.

Customer question: How much does standard shipping cost for a $25 order?

| | Without RAG | With Grounded RAG |
|---|---|---|
| Knowledge supplied | No business policy | Retrieved POL-002 Shipping Policy (plus two other candidates) |
| Actual answer | $5.00 | $5.99 |
| Correct policy price | $5.99 | $5.99 |
| Elapsed | 7.005 s | 10.03165 s |

Actual direct Granite response:

> For a standard shipping cost on a $25 order, it is $5. This cost applies to orders shipped within the contiguous United States.

Actual Grounded RAG response:

> According to Policy POL-002, standard shipping costs $5.99 for orders under $50. Therefore, for a $25 order, the standard shipping cost is $5.99.

Granite invented a price and an unsupported geographic restriction without the policy. RAG supplied the actual business knowledge. The prompts also differ, so this is a qualitative teaching comparison, not a controlled context-only experiment. Neither call retrains the model. Model weights remain unchanged; independent invocations do not accumulate business knowledge. Warm-up and caching are not learning.

```bash
time docker compose exec ollama ollama run granite4:3b \
  'You are a customer service representative for The Caffeinated Moose. How much does standard shipping cost for a $25 order? Answer in no more than two sentences.'
python -m demo03_rag.grounded_rag \
  'How much does standard shipping cost for a $25 order?'
```

Single quotes preserve the literal dollar sign in Bash/Zsh. This is a shell detail, not a RAG concept.

A second direct comparison asked whether an unopened bag could be returned after 20 days. Without policy context Granite replied: “Yes, you may return an unopened bag of coffee within 20 days of purchase for a full refund. Please ensure the coffee is in its original, unopened packaging.” (9.049 s). It reached the correct eligibility conclusion but asserted an unsupported timeframe. Do not use this less clear example to introduce RAG.

**RAG augments the prompt, not the model. A plausible answer is not necessarily a correct answer.**

### Revised teaching sequence

1. Establish the knowledge-access problem with the shipping comparison (recorded outputs or live commands).
2. Explain RAG and the six-step workflow; distinguish Behavior, Intent and Knowledge.
3. Demonstrate Basic RAG and the observed return eligibility failure.
4. Diagnose the failure through direct Granite CLI experiments.
5. Demonstrate Enhanced RAG and positive, negative and boundary tests.
6. Explain missing knowledge, out-of-domain questions and similarity heuristics; demonstrate Grounded RAG.
7. Explain the regression, attempted fixes, rollback and post-rollback verification; disclose the remaining failure.
8. Show broader policy results, including top-K and the Amber PayPal case.
9. Transition to deterministic business logic, tools, MCP and agents.

Teaching beats, not a commitment to nine separate slides. Consolidate for the 60–90 minute talk. Keep the shipping example as the opening hook. Use recorded outputs as fallback; live responses can vary.

## 2. RAG fundamentals and architecture

**RAG (Retrieval-Augmented Generation) is a technique for augmenting LLM generation with retrieved knowledge.**

1. User asks a question.
2. Generate an embedding for the user's question using Nomic.
3. Perform semantic search against MongoDB using the query embedding to retrieve relevant business policy documents.
4. Combine retrieved policies, instructions (including the two-sentence constraint) and original question into the augmented prompt/messages.
5. Submit the augmented prompt to the generative LLM (Granite).
6. Return the generated answer.

The vector database returns original policy text and metadata, not embeddings to be decoded back into text. RAG is not itself a search algorithm; semantic search is our retrieval technique.

```mermaid
flowchart TD
    Q[Customer question] --> N[Nomic: query embedding]
    N --> M[MongoDB: top 3 policies]
    M --> C[Format retrieved policy text]
    C --> P[Augmented messages]
    Q --> P
    S[System Prompt: behavioral instructions] --> P
    P --> G[Granite: generate response]
    G --> A[Customer answer]
```

| Stage | Responsibility | Implementation |
|---|---|---|
| Retrieval | Find relevant knowledge | Nomic + MongoDB |
| Augmentation | Supply context and question | Python / LangChain messages |
| Generation | Synthesize answer | Granite |

The embedding model transforms text into vectors; MongoDB performs similarity search; Granite generates text. Neither model needs to know about the other. Python orchestrates the workflow. Updating a policy and regenerating its embedding updates the external knowledge base without retraining Granite.

### Behavior, Intent and Knowledge

| Concern | Responsibility | Implementation |
|---|---|---|
| System Prompt (Behavior) | Defines how the LLM should behave | `SystemMessage` |
| User Prompt (Intent) | Defines what the user is asking for | Original customer question |
| Retrieved Context (Knowledge) | Supplies relevant business knowledge | Policy IDs, titles and content |

Our application augments the user message (`HumanMessage`) with retrieved policy text. Two separate messages are sent to Granite. Placement of retrieved context in the human message is a design choice, not a universal RAG requirement. System instructions guide behavior but do not guarantee compliance.

**Semantic search finds relevant information. RAG uses that information to generate an answer.** This is a predetermined Python workflow, not an agent: the application always retrieves before generating.

## 3. Local environment and model selection

- Existing Intel MacBook Pro, Python 3.13.5 Conda environment `caffeinated-moose`, Docker-hosted Ollama and MongoDB; no cloud or Kubernetes.
- Reuse Day 2 Compose and ingested six policies; no dependency or Compose changes required for Day 3.
- Retained `granite4:3b` (2.1 GB) and `nomic-embed-text:v1.5` (274 MB).
- Branch: `feature/rag` from main. Day 1 and Day 2 demonstration code remains frozen.
- Proposed live-demo target: <=15 seconds total response time; not a production SLO.

### Challenger experiment: Qwen vs Granite

Temporarily pulled `qwen3:1.7b` (1.4 GB). `ollama show` reported architecture qwen3, 2.0B parameters, Q4_K_M, context length 40960, completion/tools/thinking capabilities, thinking default true. The tag says 1.7b while the local metadata reports 2.0B; preserve both as observed rather than reconcile speculatively.

```bash
docker compose exec ollama ollama pull qwen3:1.7b
docker compose exec ollama ollama show qwen3:1.7b
time docker compose exec ollama ollama run qwen3:1.7b --think=false \
  "What is the difference between a latte and a cappuccino?"
time docker compose exec ollama ollama run granite4:3b \
  "What is the difference between a latte and a cappuccino?"
```

Thinking disabled means suppressing the model's explicit extended thinking mode, not eliminating all reasoning. Each command was run twice.

| Model | First | Subsequent | Qualitative result |
|---|---:|---:|---|
| Qwen | 95.17 s | 101.57 s | Verbose, inconsistent and inaccurate |
| Granite | 59.657 s | 46.849 s | More concise, better overall, not perfect |

Qwen produced lengthy multi-section answers, incorrectly described a flat white as a milk layer, classified an Americano as a cappuccino variation, and asserted unsupported bean/filtering and roast differences. Granite also had some questionable ratio descriptions but was substantially more suitable in these trials. Speaker joke: “Commander Data as a barista.”

**Smaller models do not necessarily produce faster application responses.** Output length matters. Token counts and throughput were not measured; these are wall-clock observations, not controlled hardware or engine benchmarks. Native tool-calling reliability remains to be tested in later demos.

### Constrain response verbosity before replacing infrastructure

```bash
time docker compose exec ollama ollama run granite4:3b \
  "What is the difference between a latte and a cappuccino? Answer in no more than two sentences."
```

| Granite test | Elapsed |
|---|---:|
| Original first | 59.657 s |
| Original subsequent | 46.849 s |
| Constrained 1 | 12.392 s |
| Constrained 2 | 11.381 s |
| Constrained mean | 11.8865 s |

Observed mean reduction relative to the subsequent unconstrained baseline: 74.6%; observed speedup 3.94x. Both constrained responses accurately summarized the milk/foam distinction. Output length, warm-up and caching were not independently isolated.

**Optimize the workload before replacing the infrastructure.** Conciseness improves customer experience and may reduce latency and token-priced inference costs. Warm up the model before presenting; prepare recorded fallback output. Retain Granite and Nomic; Qwen challenger removed, inventory verified. No Compose change.

```bash
docker compose exec ollama ollama rm qwen3:1.7b
docker compose exec ollama ollama list
```

## 4. Demonstration design and code reuse

```text
caffeinated-moose/
  demo02_embeddings/semantic_search.py
  demo03_rag/
    basic_rag.py
    enhanced_rag.py
    grounded_rag.py
  data/policies.json
  compose.yaml
```

| Function | Responsibility | Source |
|---|---|---|
| `generate_query_embedding(query)` | Nomic embedding via LangChain | Day 2 |
| `search_policies(embedding, limit=3)` | MongoDB exact vector search, original text and scores | Day 2 |
| `display_results(policies)` | Diagnostics | Day 2 |
| `build_context(policies)` | Format policy ID, title, content | Basic RAG; reused |
| `generate_answer(query, context)` | Construct messages; invoke Granite | Each Day 3 demo |
| `main()` | Orchestration and timing | Each Day 3 demo |

```python
embedding = generate_query_embedding(query)
policies = search_policies(embedding)
context = build_context(policies)
answer = generate_answer(query, context)
```

`ChatOllama(model="granite4:3b", base_url="http://localhost:11434", temperature=0)`; `SystemMessage` and `HumanMessage` via `langchain_core.messages`. Human message contains `Business policies:\n{context}\n\nCustomer question:\n{query}`. Context excludes scores, categories and vectors; diagnostics still display scores. Temperature zero reduces sampling variability but does not guarantee deterministic behavior.

Execute from `caffeinated-moose` using `python -m demo03_rag.basic_rag "question"` (or enhanced/grounded) so sibling imports resolve without path hacks. Existing `if __name__ == "__main__"` guards permit importing without executing a demo. Reuse retrieval and context construction; deliberately tolerate small duplication of orchestration and inference functions to keep teaching artifacts independent and readable. No shared framework/refactoring of previous days. Google-style docstrings, type hints, single return at end of value-returning functions. Timing uses `perf_counter()`; retrieval includes embedding, database and context construction; inference includes client construction/messages/invocation; total includes diagnostic printing and other overhead. No automated evaluation framework yet.

## 5. Demonstration 1: Basic RAG and diagnosis

Original System Prompt:

```text
You are a customer service representative for The Caffeinated Moose. Answer the customer's question using only the provided business policies. Answer in no more than two sentences.
```

```bash
python -m demo03_rag.basic_rag \
  "Can I return an unopened bag of coffee after 20 days?"
```

Actual retrieval: POL-001 Return Policy 0.9356; POL-005 Damaged Merchandise 0.7997; POL-003 Order Cancellation 0.7994.

POL-001: Customers may return unopened bags of coffee within 30 days of purchase. Opened bags cannot be returned. Refunds are issued to the original payment method.

Actual response:

> No, you cannot return an unopened bag of coffee after 20 days. Our return policy allows for unopened bags to be returned within 30 days of purchase.

Retrieval 1124.42 ms; inference 11382.02 ms; total 12506.52 ms. Correct policy ranked first, two sentences, performance target met, **wrong conclusion**.

### Systematic diagnosis (essential presentation material)

1. Observe the failure and verify retrieved policy text/rank.
2. Isolate generation: remove MongoDB, Nomic, LangChain and orchestration from the reproduction.
3. Reproduce failure with a direct Granite call containing only the relevant policy.
4. Form a hypothesis: explicit numerical comparison instructions may help.
5. Test the hypothesis independently; generalize the instruction in the System Prompt.
6. Verify positive, negative and boundary conditions; preserve the original demo.

Direct reproduction:

```bash
time docker compose exec ollama ollama run granite4:3b \
  "Business policy: Customers may return unopened bags of coffee within 30 days of purchase. Customer question: Can I return an unopened bag of coffee after 20 days? Answer in no more than two sentences."
```

> No, you cannot return an unopened bag of coffee after 20 days as it exceeds the 30-day return policy. Please ensure to make the return within the stated timeframe.

Elapsed 9.652 s. Failure reproduced without retrieval or integration dependencies. This localizes the observed failure to model generation in this reproduction; it does not establish the internal neural cause or rule out all integration problems in general.

Targeted experiment:

```bash
time docker compose exec ollama ollama run granite4:3b \
  "Business policy: Customers may return unopened bags of coffee within 30 days of purchase. Customer question: Can I return an unopened bag of coffee after 20 days? First compare the elapsed days with the maximum allowed days, then determine eligibility. Answer in no more than two sentences."
```

> The elapsed time of 20 days is less than the maximum allowed return period of 30 days. Therefore, you are eligible to return an unopened bag of coffee after 20 days.

Elapsed 8.830 s. Successful targeted hypothesis test. **Grounding does not guarantee correct reasoning.** We did not randomly change the model, database or embedding algorithm. AI debugging follows familiar engineering principles: isolate, reproduce, hypothesize, test, verify.

## 6. Demonstration 2: Enhanced RAG

Preserve Basic RAG. Introduce `enhanced_rag.py`, reusing the same context and retrieval. Add three generic behavioral instructions before the two-sentence constraint:

```text
Identify the applicable policy and evaluate its conditions against the customer's situation.
Explicitly compare numerical values when applicable.
Ensure your conclusion is consistent with the policy.
```

Same model, retrieval, intent and context for same-question comparisons; only intended behavioral change is System Prompt. Do not hardcode return-policy conditions into behavioral instructions.

| Question | Relevant policy / score | Actual answer | Retrieval ms | Inference ms | Total ms |
|---|---|---|---:|---:|---:|
| 20-day unopened return | POL-001 .9356 | Eligible | 377.39 | 12661.83 | 13039.30 |
| 40-day unopened return | POL-001 .9358 | Ineligible | 114.88 | 6269.84 | 6384.82 |
| Exactly 30 days | POL-001 .9595 | Eligible | 112.18 | 5498.91 | 5611.20 |

Actual positive response:

> According to POL-001, unopened bags of coffee can be returned within 30 days of purchase. Your return is eligible as you have not exceeded the 30-day period.

Actual negative response:

> According to POL-001, unopened bags of coffee can only be returned within 30 days of purchase. Your return request exceeds this timeframe, so it is not eligible under this policy.

Actual boundary response:

> Yes, you can return an unopened bag of coffee exactly 30 days after purchase, as per Policy POL-001.

Assume inclusive 30-day period for the demo. All three pass, within latency target. Policy identifiers were supplied in context; model cited them without an explicit citation instruction. Traceability is useful, not proof of correctness. **Same knowledge. Same intent. Same model. Different behavioral instructions.**

### Missing knowledge and out-of-domain tests

Military discount question: “Do you offer a discount to military veterans?” Retrieved POL-002 .7338, POL-003 .7313, POL-006 .7210. Total 12762.02 ms (retrieval 130.59, inference 12631.35).

> According to our Shipping Policy (POL-002), there is no mention of any discounts for military veterans. Our standard shipping cost is $5.99, and orders of $50 or more qualify for free standard shipping. However, there are no specific discounts for military veterans as per our current policies.

Fail: unsupported conclusion, irrelevant shipping information, three sentences. Absence of evidence is not evidence of absence.

Out-of-domain question: “Who won the Super Bowl in 2016?” Retrieved POL-003 .6751, POL-006 .6722, POL-002 .6693. Total 13432.27 ms (retrieval 101.48, inference 13330.70).

> I'm sorry, but as a customer service representative for The Caffeinated Moose, I don't have the capability to provide information about sports events such as the Super Bowl. My role is to assist with inquiries related to our business policies, specifically POL-003, POL-006, and POL-002.

Partial pass: declined but cited irrelevant policies; role restriction is not necessarily lack of capability. The top three documents are returned even when they lack the answer.

## 7. Similarity heuristics and retrieval quality

Define colors before using them in slides or charts. These ranges are application-specific heuristics derived from our observations, **not an industry standard**.

| Color | MongoDB vector search score | Meaning |
|---|---|---|
| Green | 0.85 <= score <= 1.00 | Strong semantic relevance |
| Amber | 0.70 <= score < 0.85 | Moderate semantic relevance |
| Red | 0.00 <= score < 0.70 | Weak semantic relevance |

Use these to interpret observations, not to enforce filtering. A color indicates relevance, not correctness, eligibility, or a calibrated probability. The ranges apply to MongoDB's normalized cosine scores (0–1), not the Day 2 raw cosine similarity experiment (-1 to 1). No Day 1 or Day 2 code or notes changes required for ranges.

| Question | Highest score | Color |
|---|---:|---|
| 30-day return | .9595 | Green |
| 40-day return | .9358 | Green |
| 20-day return | .9356 | Green |
| Military discount | .7338 | Amber |
| Super Bowl | .6751 | Red |

**The most relevant documents are not necessarily relevant enough.** The Amber PayPal case later demonstrates that moderate relevance can still be sufficient. Do not hard-filter based on this heuristic. Calibrated thresholds, hybrid search and reranking are deferred.

## 8. Demonstration 3: Grounded RAG, regressions and rollback

Introduce `grounded_rag.py`; preserve Basic and Enhanced. The three files are successive prompt versions of the same RAG architecture, not three distinct architectural patterns.

### Grounded v1: Handle insufficient knowledge

Add the following after the Enhanced reasoning instructions and before the two-sentence constraint:

```text
If the provided policies do not contain enough information to answer the question, explicitly state that you have insufficient information.
Do not infer that a policy or benefit does not exist simply because it is not mentioned.
Do not include irrelevant policy information.
```

| Test | Actual response | Total ms |
|---|---|---:|
| Military discount | Insufficient information. The provided policies do not mention any discounts for military veterans. | 10599.38 |
| Super Bowl | Insufficient information. The business policies do not cover sports results. | 5245.31 |
| 20-day return | No, you cannot return an unopened bag of coffee after 20 days due to the 30-day return policy (POL-001). | 7177.65 |

Both insufficient-knowledge cases improved, but positive eligibility regressed. Retrieval scores unchanged. **Changes to prompts can introduce functional regressions, just like code changes.**

### Grounded v2: Specificity and ordering (final retained version)

Remove the earlier two numerical/conclusion instructions and replace/reposition them immediately before the response length constraint:

```text
When numerical conditions apply, explicitly compare the customer's values with the policy limits before stating your conclusion.
Ensure your conclusion follows from that comparison and is consistent with the applicable policy.
```

Rationale: more explicit instructions and a logical sequence (role, sufficient knowledge, exclude irrelevant material, evaluate conditions, answer). Positioning may affect instruction salience (possible recency effect). Both wording and placement changed; the experiment cannot identify the independent contribution of either, and the internal cause is unconfirmed.

Initial 20-day retest passed (12908.35 ms); 40-day test failed (8188.19 ms); military and sports tests passed (military timing not supplied in this run; sports 8230.72 ms). The 40-day failure was a different problem:

> Insufficient information. POL-001 specifies a 30-day return window for unopened bags of coffee, but no policy addresses returns beyond this period.

The existing policy is sufficient to conclude ordinary return ineligibility, assuming no exception. Granite confused a negative conclusion with an unknown conclusion.

| Conclusion | Meaning |
|---|---|
| Eligible | Sufficient knowledge; conditions satisfied |
| Ineligible | Sufficient knowledge; conditions not satisfied |
| Unknown | Insufficient knowledge to determine eligibility |

### Grounded v3: Unsuccessful additional instruction

Added immediately before numerical comparison:

```text
If an applicable policy establishes conditions or limits that the customer does not satisfy, state that the customer is not eligible rather than claiming insufficient information.
```

20-day test immediately failed:

> No, you are not eligible for a return under POL-001 because the return window is 30 days from the date of purchase, and 20 days exceeds that limit.

Total 15043.39 ms. Other four tests not run on this version. User reverted the addition. Full restored v2 suite: 20 days pass (9688.90 ms); 40 days fail (6268.62 ms); 30 days pass (6425.58 ms); military pass (6624.40 ms); sports pass (6435.12 ms).

### Grounded v4: Final simplification experiment

Replace the absence-of-evidence instruction (do not infer a policy or benefit does not exist) with:

```text
Distinguish between missing policy information and failure to satisfy an existing policy.
```

Hypothesis: simplify instead of continually accumulating constraints. Full suite again 4/5; 40-day response:

> Insufficient information. The Return Policy (POL-001) specifies a 30-day return window for unopened bags of coffee, but does not mention extensions beyond this period.

The first two timing blocks were interleaved (6962.85 and 10527.69 ms); do not assign them definitively. Remaining totals: 30 days 5721.32 ms; military 5434.06 ms; sports 7718.55 ms. All recorded totals below target. No functional improvement; revert per agreed exit criteria. No more prompt refinements.

### Final frozen System Prompt (restored v2)

```text
You are a customer service representative for The Caffeinated Moose. Answer the customer's question using only the provided business policies. Identify the applicable policy and evaluate its conditions against the customer's situation. If the provided policies do not contain enough information to answer the question, explicitly state that you have insufficient information. Do not infer that a policy or benefit does not exist simply because it is not mentioned. Do not include irrelevant policy information. When numerical conditions apply, explicitly compare the customer's values with the policy limits before stating your conclusion. Ensure your conclusion follows from that comparison and is consistent with the applicable policy. Answer in no more than two sentences.
```

### Post-rollback verification (final baseline)

A rollback is not complete until the restored behavior has been verified. User insisted on rerunning all five cases after the last rollback; task was reopened until evidence was available.

| Case | Expected | Actual | Retrieval ms | Inference ms | Total ms | Result |
|---|---|---|---:|---:|---:|---|
| 20 days | Eligible | Eligible | 107.34 | 8139.54 | 8247.21 | Pass |
| 40 days | Ineligible | Insufficient information | 113.24 | 6510.66 | 6624.01 | Fail (known) |
| 30 days | Eligible | Eligible | 112.62 | 4980.51 | 5093.22 | Pass |
| Military discount | Unknown | Insufficient information | 105.54 | 4366.99 | 4472.61 | Pass |
| Super Bowl | Decline / unknown | Insufficient information | 118.08 | 5386.00 | 5504.20 | Pass |

Actual final responses, in order:

> According to POL-001, unopened bags of coffee can be returned within 30 days of purchase. Your return is eligible as you are within the 30-day window.

> Insufficient information. POL-001 specifies a 30-day return window for unopened bags of coffee, but no policy addresses returns beyond this period.

> Yes, you can return an unopened bag of coffee exactly 30 days after purchase, as per Policy POL-001.

> Insufficient information. The provided policies do not mention any discounts for military veterans.

> Insufficient information. The customer's question is not related to any of our business policies.

Acceptance: 4/5 functional; all 5 under 15 s; no new regressions in this suite; two-sentence constraint met. Known limitation accepted for POC, not resolved. Numerical comparison is not always explicitly stated despite the instruction. Freeze prompt. Do not claim production reliability or that Grounded is universally better than Enhanced.

## 9. Broader policy validation: Does the prompt generalize?

Objective: verify the frozen prompt works beyond returns without per-policy behavioral instructions. Execute from `caffeinated-moose`:

```bash
python -m demo03_rag.grounded_rag 'How much does standard shipping cost for a $25 order?'
python -m demo03_rag.grounded_rag "My coffee arrived damaged three days ago. What are my options?"
python -m demo03_rag.grounded_rag "Can I pay for my order using PayPal?"
python -m demo03_rag.grounded_rag "Can I order coffee that is currently out of stock?"
python -m demo03_rag.grounded_rag "Can I cancel my order before it ships?"
```

| Policy | Ranked policies (ID: score) | Correct rank | Relevant score/color | Retrieval ms | Inference ms | Total ms |
|---|---|---:|---|---:|---:|---:|
| Shipping | 002:.9039; 003:.7488; 005:.7218 | 1 | .9039 Green | 193.83 | 9837.67 | 10031.65 |
| Damaged | 001:.8587; 005:.8527; 003:.7508 | 2 | .8527 Green | 143.43 | 10403.25 | 10546.76 |
| Payment | 006:.8329; 002:.8002; 003:.7852 | 1 | .8329 Amber | 297.29 | 9112.38 | 9409.76 |
| Inventory | 004:.8859; 001:.8197; 003:.7748 | 1 | .8859 Green | 105.64 | 8086.68 | 8192.41 |
| Cancellation | 003:.9008; 004:.8143; 002:.7910 | 1 | .9008 Green | 104.66 | 7055.34 | 7160.08 |

Actual answers:

- Shipping: “According to Policy POL-002, standard shipping costs $5.99 for orders under $50. Therefore, for a $25 order, the standard shipping cost is $5.99.”
- Damaged: “Based on Policy POL-005, you can request a replacement or full refund for the damaged merchandise at no additional cost, as long as you report the damage within seven days of delivery.”
- Payment: “Yes, you can pay for your order using PayPal, as it is one of the accepted payment methods according to our Payment Policy (POL-006).”
- Inventory: “According to POL-004, products that are out of stock cannot be ordered. You may request notification when the coffee becomes available again.”
- Cancellation: “Yes, you can cancel your order before it ships. According to Policy POL-003, customers may cancel an order before it has shipped.”

All five answers correct for the questions asked; cancellation omitted the full refund detail anticipated in the expected answer, acceptable because the question only asked whether cancellation was allowed. All five within latency target.

### Two architectural insights

**Top-K matters.** Damaged Merchandise ranked second (.8527) behind Return Policy (.8587), but Granite selected the correct policy from the three candidates. Had we retrieved only one, it would not have received POL-005. Semantic similarity ranking is not necessarily business relevance ranking. This supports retrieving multiple candidates in this example; it does not establish K=3 as universally optimal.

**Amber does not mean unusable.** PayPal (.8329) yielded a correct answer. A strict Green-only filter would discard the relevant policy. Similarity scores are indicators of relevance, not guarantees of answerability.

### Combined final validation

- 9/10 functional cases passed (four post-rollback cases plus five broader cases); one known negative eligibility failure.
- 10/10 total elapsed times <=15 seconds (4.47–10.55 seconds across final suite).
- All six policies successfully exercised at least once. Correct relevant policy retrieved in every in-domain case in this suite; two deliberately unanswerable cases have no applicable policy.
- These are observed case results, not a statistically established 90% application accuracy rate or proof of production readiness.
- No further prompt changes; no new models or relevance filters.

## 10. Engineering themes, presentation takeaways and transition

### Key takeaways: Supplying business knowledge

**The Big Idea: RAG supplies business knowledge
without retraining the model.**

- RAG augments the prompt, not the model.
- Semantic search retrieves knowledge; RAG uses that
  knowledge to generate an answer.
- Behavior, Intent and Knowledge are distinct
  architectural concerns.
- Prompt engineering guides behavior but does not
  guarantee correctness.
- Grounding does not guarantee correct reasoning.
- Retrieval quality and answer correctness must be
  evaluated independently.

**Why it matters:** We can ground AI-generated
responses in authoritative and evolving business
knowledge without retraining the generative model.

### Beyond RAG: Knowledge versus execution

Knowing the business rules is not the same as
correctly applying them.

Our return eligibility experiments demonstrated
that an LLM can retrieve and understand the
applicable policy yet reach an incorrect conclusion.

Critical deterministic business rules should be
enforced by conventional application code, not
delegated exclusively to a generative LLM.

**Architectural progression:** We can now retrieve
business knowledge and use it to generate grounded
responses. Next, we will enable the application to
invoke business capabilities through tool calling
and the Model Context Protocol (MCP).

- **AI engineering is still software engineering.**
- **A proof of concept is an excuse to reduce scope, not an excuse to abandon engineering discipline.**
- **AI architecture is still based on core system design principles.**
- Separation of concerns: Behavior, Intent, Knowledge; retrieval vs generation; model responsibilities; orchestration vs domain logic.
- Loose coupling, function composition, focused responsibilities, clear contracts, code reuse, documentation, measurement, systematic debugging, positive/negative/boundary tests, rollback verification.
- Prompt engineering is an engineering activity: conciseness, specificity, logical instruction ordering, potential position effects, simplicity, regression testing. More instructions do not necessarily produce better behavior.
- RAG supplies knowledge, not guaranteed reasoning. Retrieval quality and answer correctness require separate evaluation. A policy citation does not prove correctness.
- Distinguish a negative conclusion from an unknown conclusion. Absence of knowledge is not knowledge of absence.
- Optimize the workload before replacing infrastructure. Smaller models do not necessarily yield faster responses.
- **Let the LLM handle language; let conventional software enforce critical deterministic business rules.**

```mermaid
flowchart LR
    Q[Customer question] --> A[Future agent / orchestration]
    A --> R[Retrieve business knowledge]
    A --> T[Invoke business capability]
    T --> B[Deterministic business logic]
    R --> A
    B --> A
    A --> G[Generate customer response]
```

This is conceptual future architecture, not implemented on Day 3. Tools can expose deterministic capabilities; MCP can decouple access to those capabilities; agents can decide which capability to invoke. Tool calling does not itself guarantee correct tool selection or parameters. Preserve the existing plan for MCP and LangGraph; no new scope added here.

### Live demonstration strategy

Use shipping without/with RAG first (clear knowledge-access story). Then Basic return failure, direct reproduction and targeted CLI correction, Enhanced positive and negative results, Enhanced military discount failure, Grounded military/sports and 20-day regression success. Show the recorded 40-day Grounded limitation explicitly rather than conceal it or end the live demo with an unexpected failure. Use measured broader policy examples as evidence of generalization. Keep the sequence focused; not every experiment needs to be run live. Preserve recorded outputs for nondeterministic results or slow inference.

### Deferred enhancements

Production-grade deterministic policy evaluation, typed outputs, automated regression/evaluation harness, prompt versioning strategy, model/tool-call reliability testing, calibrated retrieval thresholds, hybrid search, reranking, security and prompt injection handling, retries/timeouts/fallbacks, richer observability/token metrics, shared RAG service/repository abstractions. Do not retrofit Days 1–2. Do not pursue these improvements in Day 3.

## 11. Private coaching retrospective (speaker preparation, not a slide)

The strongest moments were the clear shipping comparison, the Behavior/Intent/Knowledge distinction, direct model isolation, and top-K evidence. The user recognized that overwriting the Basic demonstration would erase a valuable teaching moment; preserve all three demo files. Later Grounded prompt iterations should be overwritten rather than proliferating examples, with failed outputs and diffs documented here.

Prompt refinement consumed more time than planned. The coach repeatedly proposed additional refinements after announcing stopping points; the user correctly reverted a change that made behavior worse and insisted on full post-rollback testing. Protect frozen milestones, time-box experiments, keep the verified baseline, and honor exit criteria. Do not trade audience confidence for an unnecessarily elaborate failure demonstration. Clearly distinguish an intentional limitation from broken application behavior.

The initial with/without RAG comparison was confusing because the return example happened to give the right eligibility answer without knowledge. Use shipping exclusively for that teaching objective. Explain why a task matters before implementation details (including shell quoting). When the speaker is tired, reduce cognitive load, lead with a concrete example, and stop repetitive explanation. The remaining work is documentation and Git closure, not more testing.

## 12. Closure checklist and housekeeping

- [x] 3.1 RAG objectives and feature branch.
- [x] 3.2 Model performance evaluation; Qwen removed; Granite/Nomic retained.
- [x] 3.3 Basic RAG and diagnosis.
- [x] 3.4 Enhanced/Grounded RAG, rollback verification and known limitation accepted for POC.
- [x] 3.5 Broader policy testing.
- [x] 3.6 With/without RAG comparison (shipping chosen for presentation).
- [x] 3.7 Measurements and presentation fodder consolidated in this draft.
- [x] 3.8 User review and save this file to `docs/day03_presentation_notes.md`.
- [x] Append Day 3 Granite performance findings and two-sentence constraint to `docs/day01_presentation_notes.md` (append-only; review actual file first). Preserve all original Day 1 demonstrations and measurements.
- [x] No Day 2 amendments needed; similarity ranges introduced in Day 3 only.
- [x] Review Git status/diff, commit, push, PR, review, merge, branch cleanup.
- [x] Day 4 handoff; confirm scope against existing plan.

Suggested initial closure commands (run locally after saving notes):

```bash
git status --short
git --no-pager diff
git diff --check
```

Untracked demo files will not appear in ordinary `git diff` until staged; review them and the staged diff before committing. No Git operations were performed by the assistant. Day 3 is not officially closed until local review and merge are confirmed.

Notes follow the Day 2 document's structure and are compiled from the Day 3 preparation conversation and user-reported execution results, not independent inspection or execution of the final repository. Architecture diagrams use Mermaid for GitHub Markdown; final slides remain to be developed.

## 13. Open Defect: D3-BUG-01

### Incorrect Return Eligibility Determination

- Input: Unopened coffee returned after 40 days.
- Expected: Ineligible.
- Actual: Insufficient information.
- Status: OPEN.
- Resolution: Mandatory during Days 5–6.

### Architectural Limitation

The current RAG architecture delegates business rule
interpretation and evaluation to the generative LLM.

Although the correct business policy was retrieved,
the LLM failed to apply its conditions correctly.

Prompt engineering improved behavior but failed to
consistently resolve all eligibility conditions without
introducing regressions.

This is a known defect resulting from the limitations
of our current architecture and prompting strategy,
not a defect in semantic search or document retrieval.

### Proposed Architectural Solution

Delegate deterministic business rule evaluation to
conventional application code and expose that
functionality as a tool.

Day 4 introduces MCP as a standardized, decoupled
integration mechanism. MCP alone does not resolve
this defect.

Days 5–6 will address the defect through deterministic
business logic, agent tool invocation, orchestration,
and end-to-end regression testing.

The LLM must not override the authoritative business
decision returned by the tool.

### Acceptance Criteria

- All five existing regression tests pass.
- Deterministic return eligibility is independently tested.
- All previously successful business capabilities continue
  to function correctly.
- Correct behavior is verified end-to-end.
- The agent invokes the appropriate business capability
  and respects its authoritative result.

### Presentation Takeaways

- RAG supplies knowledge.
- Prompt engineering guides behavior.
- MCP enables integration.
- Agents orchestrate capabilities.
- Deterministic business logic enforces correctness.

Each architectural enhancement should address an actual
engineering problem rather than introduce technology
for its own sake.

AI engineering is still software engineering.

### Disposition

The Day 3 implementation is frozen, but the defect
remains open.

Resolution is a mandatory deliverable for Days 5–6,
not a stretch goal or optional enhancement.

Close D3-BUG-01 only after the architectural solution
has been implemented and successfully verified.