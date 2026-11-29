# Day 1: Presentation Notes

**Getting Started with Agentic AI: A Developer's Guide to Building AI Agents**  
CSOSUG | December 9, 2026  
Day 1 work: November 25–27, 2026

> Working presentation reference, not the final slide deck. Diagrams use Mermaid and are intended for reuse when assembling slides. Preserve the building-block teaching approach; select material for the 60–90 minute session rather than treating every topic as a required slide.

## 1. Business context

**The Caffeinated Moose** is a fictional B2C specialty coffee retailer selling coffee beans, espresso and French press equipment, and accessories.

- Proposed tagline: *Great coffee. Delivered with purpose.*
- Business capability: Order Fulfillment.
- Application: AI Fulfillment Assistant.
- Objective: Interpret customer requests, retrieve business information, and eventually coordinate business operations through an AI agent.
- Audience: experienced developers and architects, many with Java experience, who are new to agentic AI.
- Teaching strategy: introduce each building block when it solves a problem or addresses a limitation of the preceding one.

### Planned demonstration sequence

| Demo | Capability | Status |
|---|---|---|
| 01 | LLM inference, prompts, LangChain, structured output, validation | Implemented and verified |
| 02 | Embeddings and semantic search | Planned |
| 03 | RAG with MongoDB | Planned |
| 04 | MCP and tool integration | Planned |
| 05 | Agent orchestration with LangGraph | Planned |

JEV is a stretch goal only. Keep infrastructure local and containerized; no cloud or Kubernetes for this talk. Include one introductory agentic AI patterns slide later.

## 2. Recurring engineering themes

### AI Engineering Is Still Software Engineering

A proof of concept is an excuse to reduce scope, not an excuse to abandon engineering discipline.

### AI Architecture Is Still Based on Core System Design Principles

Cover the broader system design principles explicitly in the later architecture discussion.

### We Don't Throw Out Everything We Learned Before

AI introduces capabilities, abstractions and challenges. It builds upon existing engineering knowledge rather than replacing it.

**AI changes what we can build. It doesn't invalidate what we've learned about how to build systems well.**

| Principle | Application to AI |
|---|---|
| Separation of concerns | Independent business objects and inference logic |
| Loose coupling | LangChain and, later, MCP abstractions |
| High cohesion | Focused components and modules |
| Encapsulation | Client libraries hide transport details |
| Abstraction | Common interfaces and replaceable implementations |
| Data integrity | Structured output and business validation |
| Defensive programming | Guardrails and exception handling |
| Deterministic processing | Controls around probabilistic components |
| Testability | Independently verify validation and inference |
| Observability | Understand agent behavior and execution (later) |
| Reproducibility | Containerized infrastructure and pinned dependencies |

| Appropriate POC shortcuts | Poor engineering practices |
|---|---|
| Limited functionality | Poor separation of concerns |
| Simplified business models | Unnecessary coupling |
| Local Docker infrastructure | Unmanaged dependencies |
| Limited test coverage | No verification |
| Minimal configuration | Unnecessary hardcoding and duplication |
| Deferred production capabilities | Disregard for maintainability |

Slide takeaway: **Probabilistic AI surrounded by deterministic software engineering.**

### Day 1: The Big Idea

**The Big Idea: LLMs can transform natural language
into structured business data.**

Prompt engineering guides model behavior. Structured
output enables applications to consume generated
information programmatically. Deterministic validation
provides controls around probabilistic output.

**Why it matters:** We can incorporate LLM capabilities
into conventional business applications rather than
simply build conversational interfaces.


## 3. Foundational concepts

| Concept | Teaching point |
|---|---|
| NLP vs. LLM | NLP is the broader domain; LLMs are one approach. |
| LLM | A trained model, not a standalone application. |
| LLM runtime | Executes a model and exposes inference capabilities. |
| Weights | Numerical parameters learned during training. |
| Training vs. inference | Learning parameters vs. using learned parameters to generate outputs. |
| Open-weight vs. open-source | Available weights do not necessarily imply open training data, code, or unrestricted licensing. |
| Quantization | Reduced numerical precision can reduce resource requirements, with potential quality trade-offs. |
| Tokens and tokenization | Text is represented as token IDs; tokens are not necessarily words. |
| Context window | Amount of tokenized information available to a model for a request; runtime configuration may be smaller than model maximum. |
| Temperature | Controls sampling variability; low temperature does not guarantee accuracy. |
| Top-k and top-p | Restrict the candidate token distribution during sampling. |
| Cold vs. warm inference | Model loading and runtime readiness can affect latency. |
| Message roles | System, user, assistant and tool messages convey different roles. |
| Hallucinations and omissions | Generated information can be invented, inaccurate or incomplete. |
| Structured output | A schema constrains output structure; it does not guarantee business correctness. |

Additional concept preview: tool calling resembles a callback request. The model requests a tool invocation; application/runtime orchestration executes it. MCP will later help decouple tool exposure from consumers.

## 4. Development environment and reproducibility

Observed local environment: Intel Mac, 64 GB RAM, 2 TB disk; Docker Desktop allocation 8 GB (retain). Docker 29.2.1, Compose 5.0.2, Python 3.13.5, Conda environment `caffeinated-moose`, PyCharm. Repository root: `~/projects/getting-started-with-agentic-ai`. Application directory: `~/projects/getting-started-with-agentic-ai/caffeinated-moose`.

### Repository and development workflow

GitHub: https://github.com/tmarrs/getting-started-with-agentic-ai (Apache License 2.0).

```text
getting-started-with-agentic-ai/
├── .gitignore
├── LICENSE
├── docs/
├── slides/
└── caffeinated-moose/
    ├── .gitignore
    ├── compose.yaml
    ├── demo01_llm/
    ├── environment.yml
    ├── environment.lock.yml
    └── main.py
```

The root `.gitignore` excludes macOS and PyCharm artifacts; the application `.gitignore` retains its Python-specific rules. PyCharm opens the repository root with the existing `caffeinated-moose` Conda interpreter (`/opt/anaconda3/envs/caffeinated-moose/bin/python`). The CLI is the authoritative execution environment; IDE Run configurations are not required. Basic inference passed a CLI smoke test after relocation.

Use GitHub Flow: capability-based branches directly from `main`, pull requests into `main`, and branch deletion after merging. No intermediate development branch. Personal Git identity is configured locally in this repository; global and corporate Git settings remain unchanged.

After merging a pull request and deleting its remote branch:

```bash
git switch main
git pull --ff-only --prune
git branch -d <branch-name>
```

Verify with `git status` and `git --no-pager branch -a`.

| Architectural role | Implementation |
|---|---|
| Container platform | Docker |
| Local infrastructure orchestration | Docker Compose |
| LLM application framework | LangChain |
| Provider integration | ChatOllama |
| Native client | Ollama Python client |
| LLM runtime | Ollama |
| LLM | IBM Granite 4 (`granite4:3b`) |
| Data modeling and validation | Pydantic |

Ollama 0.40.18 was verified via local REST endpoint `http://localhost:11434`. No native infrastructure services required for the demos. Python applications run on the host.

### Before/after: manual provisioning vs. Compose initialization

```mermaid
flowchart LR
    subgraph Before
        A[Start runtime manually] --> B[Pull model manually] --> C[Run application]
    end
    subgraph After
        D[Docker Compose] --> E[Healthy Ollama service] --> F[One-shot model pull] --> G[Run application]
        F --> H[(Persistent model volume)]
    end
```

Reference Compose configuration from Day 1:

```yaml
services:
  ollama:
    image: ollama/ollama:0.40.18
    container_name: ollama
    ports:
      - "127.0.0.1:11434:11434"
    environment:
      OLLAMA_NO_CLOUD: "1"
    volumes:
      - ollama-data:/root/.ollama
    healthcheck:
      test: ["CMD", "ollama", "list"]
      interval: 5s
      timeout: 5s
      retries: 12
  ollama-init:
    image: ollama/ollama:0.40.18
    depends_on:
      ollama:
        condition: service_healthy
    environment:
      OLLAMA_HOST: http://ollama:11434
    entrypoint: ["ollama"]
    command: ["pull", "granite4:3b"]
    restart: "no"
volumes:
  ollama-data:
```

Known environment dependencies: `ollama==0.6.3`, `langchain==1.5.2`, `langchain-ollama==1.2.0`, `pytest==9.2.0`. Pydantic is installed; confirm its exact version and explicit pin in `environment.yml`. The model tag can change; image version pinning does not pin model weights. Do not describe an exported Conda environment as a true cross-platform lockfile.

## 5. Architectural evolution

### Stage 1: Understand the API

```mermaid
flowchart TD
    A[curl] -->|HTTP / REST / JSON| B[Ollama runtime]
    B --> C[Granite model]
```

The Docker CLI was also used for initial inference experiments. REST calls were useful for learning the protocol, not as the application programming interface.

### Stage 2: Encapsulate transport

```mermaid
flowchart TD
    A[Python application] -->|Python method invocation| B[Ollama Python client]
    B -->|HTTP / REST / JSON| C[Ollama runtime]
    C --> D[Granite model]
```

### Stage 3: Introduce a higher-level abstraction

```mermaid
flowchart TD
    A[Python application] --> B[LangChain]
    B --> C[ChatOllama integration]
    C --> D[Ollama Python client]
    D -->|HTTP / REST / JSON| E[Ollama runtime]
    E --> F[Granite model]
```

| Native Ollama client | LangChain |
|---|---|
| `Client` | `ChatOllama` |
| Message dictionaries | Typed message objects |
| `role: system` | `SystemMessage` |
| `role: user` | `HumanMessage` |
| `client.chat()` | `llm.invoke()` |
| `response.message.content` | `response.content` |

LangChain uses the native client underneath. It offers common abstractions for model invocation, prompt management, structured output, retrieval, embeddings and tool integration. Switching runtime or provider may still require configuration, capability checks, prompt changes and regression testing. Docker remains a separate infrastructure concern.

```mermaid
flowchart TD
    A[AI application] --> B[LangChain common interfaces]
    B --> C[ChatOllama: current]
    B -. illustrative .-> D[AWS Bedrock integration]
    B -. illustrative .-> E[OpenAI integration]
    C --> F[Ollama / Granite]
```

Alternative providers are illustrative; they are outside the implementation scope of this talk.

### Stage 4: Structured business data

```mermaid
flowchart TD
    subgraph Host[Python application on host]
        A[Application logic] --> B[LangChain / ChatOllama]
        A --> P[Pydantic business models]
        B <-->|Schema and typed results| P
        B --> C[Ollama Python client]
    end
    subgraph Docker[Docker container]
        D[Ollama runtime] --> E[Granite model]
    end
    C <-->|HTTP / REST / JSON| D
```

## 6. Demo 1: Technical deliverables

```text
demo01_llm/
├── basic_inference.py
├── system_prompt_inference.py
├── langchain_inference.py
├── structured_inference.py
├── order_validation.py
├── order.py
└── order_item.py
```

| Example | Teaching objective |
|---|---|
| `basic_inference.py` | Native client and basic inference |
| `system_prompt_inference.py` | System and user messages, behavioral guidance, temperature |
| `langchain_inference.py` | Framework abstraction; same prompts as native client |
| `structured_inference.py` | Extract typed business objects from natural language |
| `order_validation.py` | Deterministic constraints and aggregated validation errors |

All five examples were executed successfully from the Mac CLI. The structured inference and validation examples were subsequently refactored and independently regression-tested.

### Final business model

`order_item.py`:

```python
from typing import Literal

from pydantic import BaseModel, Field


class OrderItem(BaseModel):
    product: str = Field(
        description="Complete product description as specified by the customer"
    )
    quantity: float = Field(gt=0)
    unit: Literal["lb", "each", "unknown"]
```

`order.py`:

```python
from pydantic import BaseModel

from order_item import OrderItem


class Order(BaseModel):
    items: list[OrderItem]
```

```mermaid
classDiagram
    class Order {
        +list~OrderItem~ items
    }
    class OrderItem {
        +str product
        +float quantity
        +Literal unit
    }
    Order "1" *-- "0..*" OrderItem
```

The composition diagram is conceptual. The current schema allows an empty item list and the unit `unknown`; these are intentional simplifications, not production order acceptance rules.

### Before/after: domain model refactoring

```mermaid
flowchart TD
    subgraph Before[Before: coupled modules]
        V[order_validation.py] --> S[structured_inference.py]
        S --> M[Embedded OrderRequest and OrderItem]
        S --> L[LangChain / Ollama dependencies]
    end
    subgraph After[After: independent business objects]
        S2[structured_inference.py] --> O[order.py]
        O --> I[order_item.py]
        V2[order_validation.py] --> I
        O --> P[Pydantic]
        I --> P
        S2 --> L2[LangChain / Ollama dependencies]
    end
```

Decisions: one business object per module (project convention, not a Python requirement); no formal package hierarchy yet, so demos remain self-contained. Rename `OrderRequest` to `Order`. Remove `intent` from `Order`: intent classification concerns the customer's desired action, not the order itself. Introduce a customer request abstraction later when needed.

**AI is a capability of our application, not the foundation of our business domain model.**

## 7. Pydantic and structured inference

### Java analogy

Pydantic provides an integrated programming model roughly comparable to Jackson + Jakarta Bean Validation + JSON Schema generation tooling. Modern Java frameworks and records can also reduce boilerplate; this is an illustrative comparison, not a language benchmark.

| Capability | Java analogy | Pydantic |
|---|---|---|
| Model | POJO / record | `BaseModel` |
| Serialization | `ObjectMapper.writeValueAsString()` | `model_dump_json()` |
| Deserialization | `ObjectMapper.readValue()` | `model_validate_json()` |
| Constraints | Bean Validation | `Field(gt=0)`, `Literal` |
| JSON Schema | Schema generator | `model_json_schema()` |
| Metadata | Annotations | `Field(description=...)` |

Python type annotations alone do not enforce runtime types. Pydantic validates at runtime (with coercion where permitted by its configuration). Field descriptions guide the model but are not enforceable semantic constraints.

### Before/after: manual JSON Schema vs. model-driven inference

```mermaid
flowchart TD
    subgraph Before[Manual approach]
        A[Define schema manually] --> B[Call native client]
        B --> C[Generated JSON string]
        C --> D[Parse JSON]
        D --> E[Validate and map to objects]
    end
    subgraph After[LangChain + Pydantic]
        F[Define typed business model] --> G[Generate JSON Schema]
        G --> H[Configure structured inference]
        H --> I[Generated JSON]
        I --> J[Deserialize and validate]
        J --> K[Typed business object]
    end
```

No separate JSON Schema file is needed; Pydantic generates it dynamically. To inspect the schema from the `caffeinated-moose/` application directory:

```bash
(cd demo01_llm && python -c 'import json; from order import Order; print(json.dumps(Order.model_json_schema(), indent=2))')
```

This inspection command is proposed slide material, not a recorded Day 1 execution.

Core LangChain calls:

```python
structured_llm = llm.with_structured_output(Order, method="json_schema")
order = structured_llm.invoke(messages)
print(order.model_dump_json(indent=2))
```

The return value is a validated Pydantic object, not merely a JSON string. Pretty-printing is incidental; serialization converts the object back to JSON for display.

```mermaid
flowchart LR
    A[Python Order object] -->|Serialization: model_dump_json| B[JSON]
    B -->|Deserialization: model_validate_json| A
```

Single source of truth: the same class supports application logic, schema generation, deserialization, validation and serialization.

## 8. Experiments and observed results

### A. Model selection and performance

| Model | Cold CLI | Warm CLI | Additional observation |
|---|---:|---:|---|
| Qwen 3:4B | 80.49 s | 71.18 s | 359/371 generated tokens; reasoning persisted despite `think=false` in observed tests |
| Granite 4:3B | 17.61 s | 13.16 s | Warm REST: 19.52 s |

Granite metadata observed: approximately 3.4B parameters, Q4_K_M quantization, maximum context 131072, runtime default context 4096, completion/tools capabilities, Apache 2.0 license metadata. Keep this as observed metadata rather than a claim about every Granite variant.

Decision: provisionally select Granite for Demo 1. The 15-second latency target was not consistently achieved. These were individual observations, not controlled comparative benchmarks. Generated token counts and configurations differed. Actual agent and tool latency remains untested. Native client and LangChain system-prompt examples felt comparable to the user, but were not timed.

### B. System prompts and invented inventory

Customer: `Do you have five pounds of dark roast coffee in stock?`

Original system prompt:

> You are the AI Fulfillment Assistant for The Caffeinated Moose, an online specialty coffee retailer. Be professional, friendly and concise. Never invent inventory quantities, prices or shipping commitments.

Observed response (6.20 s):

> Yes, we do have five pounds of dark roast coffee in stock. Would you like to purchase it?

Revised experimental system prompt:

> You are the AI Fulfillment Assistant for The Caffeinated Moose. Be professional, friendly and concise. You do not have access to inventory, pricing or shipping systems. If a customer requests information from these systems, explain that you cannot verify that information. Never guess or invent business data.

Observed response (7.02 s):

> I'm sorry, but as an AI, I don't have access to real-time inventory data. I recommend checking our website or contacting our customer service for the most accurate information.

Temperature: 0.1. One observation per prompt, not evidence of guaranteed behavior. Later native client and LangChain examples used a similar revised prompt and correctly acknowledged limitations.

**Takeaway:** System prompts guide behavior; they do not enforce business truth.

### C. Structured output and semantic correctness

Customer request:

> I would like five pounds of dark roast coffee and two French presses.

Original structured output, including the original intent field:

```json
{
  "intent": "place_order",
  "items": [
    {"product": "coffee", "quantity": 5.0, "unit": "lb"},
    {"product": "French press", "quantity": 2.0, "unit": "each"}
  ]
}
```

The result satisfied structural constraints but omitted the roast characteristic. The explicit prompt and field description did not prevent the omission. A hallucination typically adds invented information; this was an omission and instruction-following failure.

Final structured inference system prompt:

> Extract order information from the customer request. Preserve all product descriptions and characteristics exactly as specified by the customer. Do not generalize product names. Do not invent missing information.

After domain refactoring and removing `intent` from the schema, the latest observed result was:

```json
{
  "items": [
    {"product": "dark roast coffee", "quantity": 5.0, "unit": "lb"},
    {"product": "French press", "quantity": 2.0, "unit": "each"}
  ]
}
```

| Criterion | Original | Latest |
|---|---|---|
| Valid schema | Pass | Pass |
| Quantity and unit | Pass | Pass |
| Roast characteristic | Omitted | Preserved |

The prompt and inference configuration were unchanged for the final refactoring. The simplified schema may have contributed, but one successful execution does not establish causation or reliability. The singular `French press` is a reasonable normalization of the requested product.

**Takeaway:** An LLM can generate perfectly valid JSON containing incorrect business data. Structural correctness does not guarantee semantic correctness.

### D. Deterministic validation

All five manual validation scenarios were verified independently of LLM inference:

| Input quantity | Unit | Expected | Observed |
|---:|---|---|---|
| -5.0 | lb | Reject | `greater_than` |
| 5.0 | gallon | Reject | `literal_error` |
| 0.0 | lb | Reject | `greater_than` |
| 5.0 | lb | Accept | Valid serialized item |
| -5.0 | gallons | Reject | Both errors in one exception |

Final regression output:

```text
2 validation errors for OrderItem
quantity
  Input should be greater than 0 [type=greater_than, input_value=-5.0, input_type=float]
unit
  Input should be 'lb', 'each' or 'unknown' [type=literal_error, input_value='gallons', input_type=str]
```

Documentation links in the actual error output are omitted here for brevity. These were manual CLI tests, not an automated pytest suite.

```mermaid
flowchart TD
    A[Customer request] --> B[Probabilistic LLM inference]
    B --> C[Structured output and Pydantic validation]
    C -->|Invalid| D[Validation error: stop downstream processing]
    C -->|Valid| E[Typed business object]
    E --> F[Business and semantic validation]
    F -->|If appropriate| G[Confirmed business operation]
```

The diagram shows a target control flow; Demo 1 does not yet implement business validation or execute orders. Possible later controls include product catalog matching, customer confirmation and explicit approval for consequential operations.

### Key takeaways: From natural language to business data

**The Big Idea: LLMs can transform natural language
into structured business data.**

- An LLM is a capability of an application, not an
  application by itself.
- System prompts guide behavior but do not guarantee
  compliance or business correctness.
- Client libraries and frameworks provide encapsulation
  and abstraction.
- Structured output enables programmatic integration
  with conventional application components.
- Structural correctness does not guarantee semantic
  correctness.
- Deterministic validation provides essential controls
  around probabilistic inference.

**Why it matters:** LLMs can participate in business
application workflows by transforming natural language
into structured information that conventional software
can process and validate.

**Engineering lesson:** Our business domain model
remains independent of our AI implementation.
Separation of concerns, abstraction, loose coupling
and data integrity still matter.

AI engineering is still software engineering.

**Architectural progression:** We can now generate
responses and extract structured business information.
However, our LLM cannot be assumed to know our
business. Next, we will explore embeddings and
semantic search to access relevant business knowledge.


## 9. Slide fodder backlog

| Before | After | Teaching objective |
|---|---|---|
| Manual model provisioning | Compose initialization | Reproducibility |
| Qwen | Granite | Model selection trade-offs |
| Direct REST | Native client | Encapsulation |
| Original system prompt | Explicit capability limitations | Prompt engineering and hallucinations |
| Native client | LangChain | Abstraction and reduced coupling |
| Natural language | Structured JSON | Programmatic integration |
| Handwritten JSON Schema | Pydantic-generated schema | Single source of truth |
| Java library stack | Pydantic | Integrated modeling and validation |
| Structurally valid but incomplete result | Complete product description on latest run | Semantic correctness and uncertainty |
| Embedded business classes | Independent modules | Separation of concerns and loose coupling |
| Probabilistic inference alone | Deterministic constraints | Guardrails |

Include the three recurring engineering themes from Section 2. Preserve layered architecture diagrams across Days 2–5. Do not assign final slide numbers yet.

## 10. Day 1 closeout and next steps

| Task | Status |
|---|---|
| Define business case | Complete |
| Establish development environment | Complete for Demo 1 |
| Learn essential LLM concepts | Complete |
| Build Demo 1 (including OO refactoring) | Complete; five examples verified, affected examples regression-tested |
| Consolidate presentation material | Complete; notes committed and relocated to repository-level `docs/` |
| GitHub repository and workflow | Complete; Day 1 deliverables merged into `main` |
| Local machine housekeeping | Complete; obsolete PyCharm project and five Udemy Kubernetes deployments removed |
| Post-relocation verification | Complete; CLI inference passed and Conda interpreter verified |

**Day 1 complete as of November 27, 2026.**

### Remaining verification and deferred work

- Confirm Pydantic exact version and explicit dependency pin in `environment.yml`.
- Verify the committed `environment.lock.yml` does not contain a machine-specific prefix. The export is retained for reproducibility.
- Native Ollama cleanup has not been independently verified; investigate only if it interferes with the demos.
- Defer further performance tuning unless necessary. Tool calling and agent latency remain untested.

### Known limitations

- Simplified schema and business objects; no production order validation, inventory integration or actual fulfillment.
- Semantic extraction improved in one run but is not guaranteed.
- Minimal exception handling and configuration externalization.
- Manual validation tests; no automated test suite demonstrated yet.
- No actual presentation slides created yet.

### Next milestone

Day 2: embeddings and semantic search. Continue the same business case and extend the existing architecture.

| Date | Milestone |
|---|---|
| November 30 | Technical implementation complete |
| December 5 | Slides and demos finalized; content freeze |
| December 6–8 | Rehearsals |
| December 9 | CSOSUG presentation |

Milestones unchanged. JEV remains optional.

## 11. Subsequent Findings from Day 3 (November 28, 2026)

### Model Selection Revisited

During Day 3 RAG development, we reconsidered Granite
due to inference latency concerns.

We evaluated Qwen 3 (1.7B) as a potential replacement,
using the same question about the difference between
a latte and a cappuccino.

| Model | Initial CLI | Warm CLI |
|---|---:|---:|
| Qwen 3:1.7B (thinking disabled) | 95.17 s | 101.57 s |
| Granite 4:3B | 59.66 s | 46.85 s |

Despite having fewer parameters, Qwen generated more
verbose responses, exhibited higher overall latency,
and produced less accurate answers in these tests.

Decision: retain Granite and remove Qwen.

### Prompt Engineering for Performance

Rather than replacing Granite, we introduced an explicit
behavioral constraint:

> Answer in no more than two sentences.

The constrained prompt produced concise, accurate answers
with substantially lower observed latency.

| Experiment | Elapsed |
|---|---:|
| Original Granite prompt (warm) | 46.849 s |
| Constrained prompt, test 1 | 12.392 s |
| Constrained prompt, test 2 | 11.381 s |
| Average constrained response | 11.887 s |

- Observed latency reduction: 74.6%.
- Observed speedup: approximately 3.94x.
- Both constrained responses met the 15-second latency target.

These are individual experimental observations, not
controlled inference throughput benchmarks.

### Presentation Takeaways

- Smaller models do not necessarily produce faster
  application responses.
- Generated output length affects inference latency.
- Prompt engineering can improve performance and
  user experience.
- Reducing generated tokens can also reduce inference
  costs in token-priced environments.
- Warm up the model before live demonstrations.
- Measure before making architectural changes.

**Optimize the workload before replacing the infrastructure.**

Prompt engineering guides model behavior but does not
guarantee compliance or business correctness.

### Disposition

Retain granite4:3b as the generative LLM.

Apply the two-sentence constraint to customer-facing
RAG demonstrations and subsequent demonstrations where
appropriate.

Preserve the original Day 1 demonstrations, prompts,
measurements and architectural decisions.

See `day03_presentation_notes.md` for the complete
Day 3 experiments, measurements and architectural
findings.

Day 1 remains officially closed.
