# Day 4: Tool Calling and Model Context Protocol (MCP)

**Presentation:** Getting Started with Agentic AI: A Developer's Guide to Building AI Agents

**Event:** Colorado Springs Open Source Users Group (CSOSUG), December 9, 2026

**Preparation date:** November 29, 2026 (instructional Day 4)

**Case study:** The Caffeinated Moose — Order Fulfillment / AI Fulfillment Assistant

> Working presentation reference, not the final slide deck. Select material for the 60–90 minute presentation. MCP is the main attraction of this section; accelerate through local tool setup. Architecture diagrams are reusable Mermaid source. Regression verification and Git closure remain pending at the time of drafting.

## 1. Presentation narrative: Why tool calling and MCP?

**Big Idea:** Tool calling enables access to business capabilities. MCP standardizes and decouples that access.

Tell the audience what they will learn, demonstrate it and explain why it matters, then reinforce what they learned.

- Day 1: LLMs transform natural language into structured business data. A model without inventory access may invent availability.
- Day 2: Embeddings relate concepts rather than merely matching vocabulary.
- Day 3: RAG supplies business knowledge without retraining the model. Knowing business rules does not guarantee correctly applying them.
- Day 4: Tools enable access to operational business capabilities; MCP exposes those capabilities independently of the AI application.

Revisit the original Day 1 customer question: **Do you have five pounds of dark roast coffee in stock?**

Day 1: Granite invented inventory availability without access to inventory data.

Day 4: Granite uses a tool to obtain the actual product record and answers: **Yes, we have 25 pounds of dark roast coffee in stock.**

No model retraining was necessary.

### Teaching sequence

1. Briefly introduce business services and tool contracts.
2. Quickly demonstrate direct service and direct tool invocation.
3. Demonstrate probabilistic tool selection AND argument extraction.
4. Establish the integrated local tool calling baseline.
5. Spend the majority of this section on MCP architecture, discovery and invocation.
6. Walk through the four integrated MCP steps using actual inputs and outputs.
7. Reinforce the architectural benefits and transition to agents.

Do not turn each development increment into a separate presentation milestone. Avoid spending three movies on The Hobbit when one would suffice.

## 2. Tool calling fundamentals

**Tool = Business Capability + Interface Contract.**

A tool contract describes the name, purpose and arguments of a capability. Meaningful names, descriptions and argument definitions provide context for inference. Ambiguous or overlapping descriptions can lead to incorrect selection.

Granite receives the customer query and available tool contracts and generates a structured invocation request. It infers both the tool name and the arguments. This is generative inference, not an explicitly programmed matching algorithm, keyword router, or a Nomic/MongoDB semantic search operation.

Structured output (Day 1) represents business data using a schema. A tool call represents a request to invoke a capability with arguments. A tool call does not itself execute the service.

| Component | Responsibility |
|---|---|
| Granite | Infers tool and arguments; later generates a customer answer |
| LangChain | Defines/exposes local tool contracts and supports invocation |
| Application (pytest in the demos) | Coordinates inference and invokes the selected tool |
| Business tool | Invokes underlying business service |
| Business service | Executes deterministic business logic |

Probabilistic selection and response generation surround deterministic business execution. Deterministic execution means the same inputs, rules and state produce the same result; it does not guarantee that buggy business logic is correct. Temperature zero does not establish a general correctness guarantee for inference.

Optional analogy for experienced developers: a structured tool request resembles a Command; resolving a tool implementation is factory-like, but need not create an object. Do not turn this into a GoF pattern lecture.

## 3. Business capabilities, data and service architecture

The new `business/` package contains Pydantic models for existing products, orders, order items and shipments. The `services/` package encapsulates access to JSON fixture data. Day 1 order extraction objects remain unchanged: they represent a different responsibility from existing operational orders.

| Product ID | Product | Unit price | Available quantity |
|---|---|---:|---:|
| PRD-001 | Dark Roast Coffee | 16.99 | 25 lb |
| PRD-002 | Medium Roast Coffee | 14.99 | 40 lb |
| PRD-003 | Light Roast Coffee | 15.99 | 0 lb |
| PRD-004 | French Press | 29.99 | 12 each |
| PRD-005 | Espresso Machine | 249.99 | 3 each |

Orders: ORD-1001 SHIPPED, ORD-1002 PROCESSING, ORD-1003 DELIVERED. Shipments: ORD-1001 IN_TRANSIT via UPS (TRACK-1001), ORD-1003 DELIVERED via FedEx. ORD-1002 has no shipment.

- `data/products.json`, `data/orders.json`, `data/shipments.json` are local fixtures, not live retailer systems.
- `ProductService.get_product(product_name)` performs a case-insensitive exact name lookup after trimming whitespace. It does not use the product ID as the input.
- `OrderService.get_order(order_id)` and `ShipmentService.get_shipment(order_id)` normalize IDs and perform deterministic lookups.
- Services validate data on load using Pydantic and return a business object or None. Shipment lookup alone does not distinguish an unknown order from an unshipped order.
- The service layer hides the data source. A future implementation could use a database or external business system without changing the tool contract.
- Separate concerns: business models do not depend on services, and services do not depend on AI frameworks.

## 4. Establish the local tool calling baseline quickly

`demo04_tools/business_tools.py` defines the three LangChain tools using `@tool`, type hints and docstrings: `get_product(product_name)`, `get_order(order_id)`, `get_shipment(order_id)`. Each invokes its corresponding service and returns JSON or a meaningful not-found message.

| Test module | Teaching purpose |
|---|---|
| `test_business_models.py` | Validate fixture data (engineering verification) |
| `test_business_services.py` | Direct service selection and execution |
| `test_business_tools.py` | Direct tool selection and execution |
| `test_tool_selection.py` | First probabilistic tool selection |
| `test_parameterized_tool_selection.py` | Multiple intents and inferred arguments |
| `test_integrated_tool_calling.py` | Full local tool calling and customer response |

Direct service invocation: the application knows which service to invoke. Direct tool invocation: the application knows which tool to invoke, not the underlying service implementation. Probabilistic tool selection: the application provides available contracts; Granite selects a tool and generates its arguments.

```mermaid
flowchart TD
    A[Application / pytest] <-->|Query and inference result| G[LangChain / Granite]
    A <-->|Tool invocation and business data| T[Locally registered business tools]
    T <-->|Business operation| S[Business services]
    S --- D[JSON business data]
```

The application imports the local tools, binds them to Granite, receives a tool call, resolves the tool object by name, invokes it with the inferred arguments, then passes the tool result back to Granite for the customer answer.

A separate dispatcher module and dispatcher test were initially implemented and passed, but were judged unnecessary for this POC. A small dictionary lookup inside the integrated example is sufficient. Confirm the separate dispatcher files are absent during Git review. This is a scope reduction, not a rejection of independent testing.

### Observed probabilistic tool selection

| Customer question | Selected tool | Extracted argument | Latency |
|---|---|---|---:|
| Do you have five pounds of dark roast coffee in stock? | get_product | product_name: dark roast coffee | 14.80 s |
| What is the status of order ORD-1001? | get_order | order_id: ORD-1001 | 5.25 s |
| Where is my shipment for order ORD-1001? | get_shipment | order_id: ORD-1001 | 6.25 s |

All three parameterized cases passed. The order and shipment questions share an ID but express different intents. The expected test values are never passed to Granite. Pytest parameterization binds each tuple to named function parameters and runs the same function once per case; it does not perform AI selection.

Integrated local tool calling produced the correct answer in 14.74 s initially and 14.26 s after installing MCP dependencies. Preserve this baseline; do not replace the earlier demonstrations.

## 5. MCP fundamentals and architectural evolution

**Same intelligence. Same business capabilities. Looser coupling.**

MCP (Model Context Protocol) standardizes how AI applications access externally exposed capabilities. The host application uses an MCP client to discover and invoke tools from an MCP server. Granite still selects the tool and arguments; MCP does not perform the inference.

Server primitives: tools (execute capabilities), resources (provide contextual data), prompts (reusable prompt templates). Only tools are implemented here. MCP uses JSON-RPC; stdio and Streamable HTTP are transport options. HTTP+SSE is the legacy transport.

| Stage | Application knowledge |
|---|---|
| Direct service invocation | Service interface and explicit selection |
| Direct tool invocation | Tool interface and explicit selection |
| LLM-driven local tool calling | Locally registered tool contracts; selection delegated to LLM |
| MCP | Server connection and dynamically discovered tool contracts; selection still delegated to LLM |

Two forms of abstraction: selection is delegated to inference; integration is encapsulated by the tool/server boundary. The app still knows the discovered tool contracts, but need not import their implementation or underlying service.

```mermaid
flowchart TD
    subgraph Host[AI Fulfillment Assistant / pytest]
        A[Application]
        L[LangChain LLM integration]
        C[LangChain MCP adapter / client]
        A <--> L
        A <--> C
    end
    L <--> G[Granite via Ollama]
    C <-->|MCP / Streamable HTTP| M
    subgraph Server[Independent MCP server container]
        M[FastMCP]
        M <--> T[Product / Order / Shipment tools]
        T <--> S[Business services]
        S --- D[JSON business data]
    end
```

### FastMCP and LangChain

FastMCP is analogous to FastAPI for MCP-facing capabilities: decorators, type hints and docstrings generate contracts, register functions and support invocation. FastAPI exposes HTTP routes; our FastMCP server uses a single `/mcp` endpoint for discovery and invocation via MCP messages.

- `demo04_tools/business_tools.py`: local LangChain `@tool` wrappers.
- `demo04_mcp/mcp_server.py`: corresponding FastMCP `@mcp.tool()` wrappers.
- Both reuse the same business services. Small wrapper duplication is intentional for independent instructional demonstrations; business logic is not duplicated.
- FastMCP server has no LangChain or Granite imports. LangChain remains in the application; its MCP adapter makes discovered tools available to it.

## 6. Deployment and reproducibility

Local infrastructure means Docker. No manual Python server startup required for the demonstration. Application/pytest runs in the local Conda environment `caffeinated-moose` (Python 3.13.5).

- Ollama image `ollama/ollama:0.40.18`, localhost 11434, Granite `granite4:3b`, Nomic `nomic-embed-text:v1.5`.
- MongoDB image `mongodb/mongodb-atlas-local:8.0.6`, localhost 27017. Remains available for RAG, not used for operational JSON lookups.
- MCP SDK `mcp==1.30.0`; LangChain MCP adapters `langchain-mcp-adapters==0.3.2`. Both installed in local Conda environment for client integration; pip check passed and direct tool calling regression passed. `environment.yml` updated and `environment.lock.yml` regenerated using established Conda export workflow.
- MCP server uses official Python base image, mounted source and fixtures, FastMCP stateless HTTP and JSON responses. No custom Dockerfile at Crawl stage.

```yaml
  mcp-server:
    image: python:3.13-slim
    container_name: caffeinated-moose-mcp
    working_dir: /app
    ports:
      - "127.0.0.1:8000:8000"
    volumes:
      - .:/app:ro
    command: >
      sh -c "pip install --no-cache-dir mcp==1.30.0 &&
             python -m demo04_mcp.mcp_server"
```

FastMCP binds `0.0.0.0:8000` inside Docker; the published port is restricted to host loopback. Client URL: `http://127.0.0.1:8000/mcp`. Read-only bind mount provides source and data without permitting container writes to them. Existing named volumes remain unchanged; they persist MongoDB data and Ollama models.

Validated `docker compose config --quiet`, full `docker compose down` and `docker compose up -d`, container status and server startup logs. MongoDB and Ollama healthy; Ollama init exited zero; MCP session manager started and Uvicorn listening. Subsequent client tests verified actual readiness.

```mermaid
flowchart TD
    A[Local Conda application / pytest]
    subgraph Docker[Docker Compose]
        O[Ollama :11434]
        M[MCP server :8000]
        B[MongoDB :27017]
    end
    A <--> O
    A <--> M
    A <-. Day 3 RAG .-> B
    M --- F[Read-only mounted source and JSON fixtures]
```

Crawl trade-offs: pip installs at container startup; server transitive dependencies and base image tag are not fully pinned, and startup requires package availability. No explicit MCP healthcheck, authentication or production hardening. The root-user pip warning was nonblocking in the container. Do not expand scope today.

Crawl → Walk → Run → Scale: future talk material. Crawl uses a standard runtime image and Compose; Walk can package custom server images; Run introduces versioned artifacts, CI/CD, monitoring and security; Scale may require replication and load balancing. No little man in DevOps: repeatable startup, not manual terminal processes.

## 7. Demonstration: MCP discovery and direct invocation

`tests/test_mcp_tools.py`

```bash
python -m pytest tests/test_mcp_tools.py -v -s
```

No imports of business tools or services. No Granite inference. `MultiServerMCPClient` abstracts client integration. Async calls execute inside `asyncio.run()` in pytest.

Step 1 discovers available tools using `await client.get_tools()`. Actual output excerpt:

```text
STEP 1: Discover available tools

Name: get_product
Description: Retrieve product details, price and inventory availability.

Args:
    product_name: Name of the product.

Arguments: {'product_name': {'title': 'Product Name', 'type': 'string'}}

Name: get_order
Description: Retrieve customer order details and order status.

Args:
    order_id: Unique customer order identifier.

Arguments: {'order_id': {'title': 'Order Id', 'type': 'string'}}

Name: get_shipment
Description: Retrieve shipment status, carrier and tracking information.

Args:
    order_id: Unique customer order identifier.

Arguments: {'order_id': {'title': 'Order Id', 'type': 'string'}}
```

Step 2 explicitly selects a discovered tool and supplies a hardcoded product name:

```python
result = await tools_by_name["get_product"].ainvoke(
    {"product_name": "Dark Roast Coffee"}
)
```

```text
STEP 2: Retrieve business data
Selected tool: get_product
Input arguments: {'product_name': 'Dark Roast Coffee'}
Business data: [{'type': 'text', 'text': '{"product_id":"PRD-001","name":"Dark Roast Coffee","unit_price":"16.99","available_quantity":25.0,"unit":"lb"}', 'id': 'lc_9cbf1351-c6c9-46ac-8120-121722b45ec6'}]
PASSED
```

Latest total pytest duration: 0.66 s. This establishes connectivity, contract discovery and remote invocation. Next replace explicit selection and hardcoded arguments with inference.

## 8. Main demonstration: Integrated LLM-driven MCP tool calling

`tests/test_integrated_mcp_tool_calling.py`

```bash
python -m pytest tests/test_integrated_mcp_tool_calling.py -v -s
```

**Discover → Infer → Retrieve → Answer.** Use these four steps consistently in code comments, slides, diagrams and verbal explanation. Show actual data crossing each boundary. Two inference calls separated by deterministic business execution.

| Step | Input | Processing | Output |
|---|---|---|---|
| 1. Discover available tools | MCP server connection | LangChain MCP client discovers contracts | Available tools, names, descriptions, arguments |
| 2. Determine tool and its arguments | Customer question, system prompt, tool contracts | Granite inference | Tool name AND extracted arguments |
| 3. Retrieve business data | Inferred tool name and arguments | Invoke selected tool through MCP; service executes | Raw business data returned to application |
| 4. Generate customer answer | Original conversation, tool request, retrieved business data | Granite inference again | Natural-language answer |

### Step 1: Discover available tools through MCP

```python
client = MultiServerMCPClient({
    "caffeinated-moose": {
        "url": "http://127.0.0.1:8000/mcp",
        "transport": "streamable_http",
    }
})
tools = await client.get_tools()
tools_by_name = {tool.name: tool for tool in tools}
```

Output: `get_product`, `get_order`, `get_shipment` with contracts. The dictionary maps each discovered name to its tool object. No local business tool imports.

### Step 2: Use Granite to determine the tool and its arguments

Point to the actual query FIRST. This is where the product name originates. The customer supplies it in natural language, not as a predefined structured argument.

```python
llm_with_tools = llm.bind_tools(tools)
query = "Do you have five pounds of dark roast coffee in stock?"
# The messages list includes the system prompt and HumanMessage(content=query).
response = await llm_with_tools.ainvoke(messages)
assert len(response.tool_calls) == 1
tool_call = response.tool_calls[0]
```

Relevant output fields:

```json
{
  "name": "get_product",
  "args": {"product_name": "dark roast coffee"}
}
```

**Granite infers both WHAT to invoke and WHAT arguments to pass.** It extracts the product name from the customer's query. No business data has been retrieved yet. Granite does not search the JSON file or infer a product ID. The five-pound quantity remains in the original conversation; the lookup only requires a product name.

### Step 3: Retrieve business data by invoking the selected tool with inferred arguments (through MCP)

```python
selected_tool = tools_by_name[tool_call["name"]]
result = await selected_tool.ainvoke(tool_call["args"])
```

At runtime, this invokes the discovered `get_product` tool with `{"product_name": "dark roast coffee"}`. The MCP server wrapper calls `ProductService.get_product(product_name)`, which finds the product by name in `products.json`.

Returned business record (decoded from the text content block):

```json
{
  "product_id": "PRD-001",
  "name": "Dark Roast Coffee",
  "unit_price": "16.99",
  "available_quantity": 25.0,
  "unit": "lb"
}
```

PRD-001 is returned data, not the lookup argument. The test uses it only for verification. Actual `result` is a list containing a text content block with the JSON string and metadata. The application has the business data now; Granite has not received it yet. There is no inference in this step. Tool execution is complete.

### Step 4: Provide business data to Granite and generate a natural-language answer

```python
messages.append(response)
messages.append(
    ToolMessage(
        content=result,
        name=tool_call["name"],
        tool_call_id=tool_call["id"],
    )
)
final_response = await llm.ainvoke(messages)
```

The application preserves the original question and the LLM's tool request, then appends the business data as a ToolMessage correlated to the request ID. Granite receives this conversation and generates the answer. No second business lookup. A structured-data consumer could stop after Step 3; a conversational customer needs Step 4.

Output: `final_response.content` = **Yes, we have 25 pounds of dark roast coffee in stock.**

### Sequence diagram

```mermaid
sequenceDiagram
    participant A as Application / pytest
    participant G as Granite via LangChain
    participant C as MCP client adapter
    participant M as FastMCP server
    participant S as ProductService
    A->>C: 1. Discover tools
    C->>M: List tools
    M-->>C: Tool names, descriptions, schemas
    C-->>A: Discovered tool objects
    A->>G: 2. Customer query + tool contracts
    G-->>A: get_product + product_name=dark roast coffee
    A->>C: 3. Invoke selected tool with inferred arguments
    C->>M: MCP tool invocation
    M->>S: get_product(dark roast coffee)
    S-->>M: Product record PRD-001, 25 lb
    M-->>C: Business result
    C-->>A: Content blocks with product JSON
    A->>G: 4. Original conversation + tool request + business result
    G-->>A: Yes, we have 25 pounds of dark roast coffee in stock.
```

### Captured execution output for slides/demo

```text
STEP 1: Discover available tools
Available tools: ['get_product', 'get_order', 'get_shipment']

STEP 2: Probabilistic tool selection
Customer question: Do you have five pounds of dark roast coffee in stock?
Selected tool: get_product
Extracted arguments: {'product_name': 'dark roast coffee'}

STEP 3: Retrieve business data
Business data: [{'type': 'text', 'text': '{"product_id":"PRD-001","name":"Dark Roast Coffee","unit_price":"16.99","available_quantity":25.0,"unit":"lb"}', 'id': 'lc_58559b40-ded6-4aa7-91eb-0c214a425b09'}]

STEP 4: Generate customer answer
Final answer: Yes, we have 25 pounds of dark roast coffee in stock.

Total elapsed: 18.77 seconds
PASSED
```

Duplicate print block omitted from this captured excerpt for clarity. Removal was recommended; confirm during final review. Test passed in 19.45 s overall. Earlier runs also produced the correct answer (19.50 s and 20.22 s workflow latency). The assertions verify selected tool, presence of PRD-001 in the result and nonempty final response; semantic correctness of the final answer was verified manually. Do not claim general answer correctness from these assertions.

## 9. Engineering verification and performance observations

`tests/test_mcp_tool_scenarios.py` parameterized verification (not a separate audience-facing demo):

| Scenario | Actual business result |
|---|---|
| get_order ORD-1001 | SHIPPED |
| get_shipment ORD-1001 | IN_TRANSIT |
| get_product Unknown Coffee | Product not found. |
| get_order ORD-9999 | Order not found. |
| get_shipment ORD-1002 | No shipment found for this order. |

All five passed in 1.21 s. Together with direct MCP product invocation, all three business capabilities were verified remotely. Malformed/missing argument and unknown-tool protocol errors remain untested; deferred to protect scope. Not-found cases are valid inputs with unsuccessful business lookups, not protocol failures.

| Operation | Observed time |
|---|---:|
| Direct service/model tests (11 cases, earlier run) | 0.05 s total |
| Three local tool adapter tests plus preceding tests (14 total) | 0.29 s total |
| Direct MCP discovery and product invocation | 0.62–0.86 s total pytest duration |
| Integrated local tool calling | 14.26–14.74 s workflow |
| Integrated MCP tool calling | 18.77–20.22 s workflow |

These are observations, not controlled benchmarks. Do not attribute the entire latency difference to MCP: model inference, warm-up and runtime conditions may vary. Integrated MCP exceeds the original 15-second reference target; optimization is deferred. The direct MCP test is inexpensive, while the integrated test includes two model calls.

## 10. Engineering themes, presentation takeaways and transition

- AI engineering is still software engineering.
- A proof of concept is an excuse to reduce scope, not an excuse to abandon engineering discipline.
- AI architecture is still based on core System Design Principles: abstraction, encapsulation, cohesion, loose coupling, separation of concerns, interface contracts, independent testability, observability and failure handling.
- RAG gives access to business knowledge; tools give access to business capabilities; MCP standardizes and decouples that access.
- Tool descriptions are semantic metadata that support inference; they are not a deterministic router.
- Show the customer query, extracted arguments, raw business result and final answer. Do not assume the audience understands the handoffs merely from method names.
- Keep the working local tool examples as instructional iterations; MCP supersedes the local integration approach for the final assistant, not the earlier teaching material.

**Reinforce the Big Idea:** Tool calling enables access to business capabilities. MCP standardizes and decouples that access.

### Transition to Days 5–6

Agents orchestrate capabilities. Our current test explicitly coordinates a single tool call and a second inference. LangGraph can manage the orchestration; do not build a custom agent framework.

D3-BUG-01 remains open and mandatory: Grounded RAG answered “Insufficient information” for unopened coffee returned after 40 days despite retrieving the relevant 30-day policy. Expected ineligible. MCP by itself does not fix this. Implement deterministic return eligibility rules as a tool and orchestrate them with the agent, then perform the agreed regression verification across the five core cases and preserve existing capabilities. Do not reopen Day 3 prompt tuning.

Future POC-to-Production talk / AI potpourri: JEV, agentic AI patterns, harness, Crawl → Walk → Run → Scale; production security, observability, error budgets, interfaces, metrics, idempotency, versioning and deployment. JEV is not required for this talk's implementation. REST/FastAPI integration is deferred.

After Day 6, during slide preparation, consider focused pytest wrappers for Days 2 and 3 (and Day 1 only if useful) to simplify demos without reopening frozen implementations or introducing comprehensive test frameworks.

## 11. Private coaching retrospective (speaker preparation, not a slide)

Today's implementation exposed a teaching problem: too many intermediate exercises, excessive terminology corrections and descriptions of architecture without actual data flow made simple concepts harder than necessary. The separate dispatcher was unnecessary for our scope; the important learning was Granite's selection AND argument extraction, followed by actual remote retrieval and response generation.

The speaker repeatedly identified scope and explanation issues. Preserve this feedback:

- Concepts, not perfect words. Correct conceptual errors, not harmless differences in wording.
- Explain the business objective and why before implementation.
- Show the actual code line and input/output that answers a question, especially the original natural-language query and where its extracted product name goes.
- Engineering verification order is not presentation order. Compress local setup and give MCP the time it deserves.
- Use staged print output for demos; no new logging framework required.
- Maintain established dependency locking and Docker conventions; don't invent new housekeeping steps.
- Resist unnecessary abstractions and performance tuning. Preserve the December 9 deadline.

## 12. Closure checklist

| Task | Status |
|---|---|
| D4-01–06 Scope, notes, environment, fundamentals, data and services | Complete |
| D4-07 Direct LLM-driven tool calling | Complete |
| D4-08 MCP fundamentals | Complete |
| D4-09 SDK, dependencies and lock manifests | Complete |
| D4-10 Docker-based MCP server | Complete |
| D4-11 Discovery and direct invocation | Complete |
| D4-12–13 MCP integration and end-to-end invocation | Complete |
| D4-14 Success and not-found scenarios | Complete within reduced scope; malformed arguments deferred |
| D4-15 Observed performance | Complete |
| D4-16 Architecture diagrams | Complete |
| D4-17 Presentation notes | Complete |
| D4-18 Final regression and dependency verification | Day 4: 26/26 passed; dependencies and Compose verified. Days 1–3 regression pending. |
| D4-19 Git diff, commit, push, PR, merge, cleanup | Complete; main synchronized and working tree clean |
| D4-20 Day 5 handoff | Complete |

Final verification complete: All 26 Day 4 tests passed in 59.54 seconds. Docker services, Python dependencies, and Compose configuration verified. Git review completed with no whitespace errors. Unnecessary dispatcher files removed. End-of-test summary output intentionally retained and verified. Earlier standalone demonstrations were not rerun. D3-BUG-01 remains deferred to Days 5–6.

Preparation schedule: Day 4 completed November 29. Complete Days 5–6 technical implementation by November 30, then slide/demo preparation December 1–5, freeze December 5, rehearse December 6–8, present December 9. Preserve overall talk structure until slide preparation.
