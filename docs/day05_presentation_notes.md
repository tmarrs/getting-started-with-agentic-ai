# Day 5 — Agent Orchestration and Business Knowledge Integration

**Presentation:** Getting Started with Agentic AI: A Developer’s Guide to Building AI Agents
**Case study:** The Caffeinated Moose
**Date:** November 30, 2026
**Status:** Technical implementation and final suite regression complete; Git closure pending.

## Big Idea

An AI agent combines operational business data and business knowledge by selecting and invoking business capabilities and synthesizing the results into a customer response.

AI engineering is still software engineering. AI architecture is still based on core system design principles.

## 1. Business objectives

- Answer customer questions about products, inventory, orders and shipments.
- Extend the assistant with business knowledge retrieved from company policies.
- Combine operational data and applicable policies to answer contextual business questions.

The business need drives the introduction of RAG, rather than technology for its own sake.

### Narrative: where we are, why, what, and where we are going

Day 4 used natural-language tool selection and explicit application code to coordinate access to operational business data through MCP. Day 5 first introduced LangGraph orchestration so the agent could dynamically select and execute tools over multiple inference cycles. Once that worked, we extended the agent with company policy knowledge through the existing MCP interface, reusing Days 2–3 retrieval building blocks. The result is an assistant that can combine actual order status with company policy to answer whether a shipped order can still be cancelled. The LLM decides, LangGraph orchestrates, and the tools execute.

| Stage | New capability |
|---|---|
| Day 1 | Natural-language inference |
| Day 2 | Find relevant business knowledge |
| Day 3 | Generate answers grounded in business knowledge |
| Day 4 | Access operational business data through tools |
| Day 5a | Dynamically orchestrate tool selection and execution |
| Day 5b | Combine operational business data and business knowledge |

## 2. Agent fundamentals

LangChain provides model integration, tool abstractions and MCP adapters. LangGraph provides stateful orchestration through nodes, edges and conditional routing. They are complementary; LangChain's higher-level agent APIs can use LangGraph underneath.

Teach the unfamiliar through the familiar: compare the graph to a finite state machine. Nodes execute work, edges govern transitions, and MessagesState carries the conversation and tool results. The LLM's tool selection is probabilistic; routing based on the presence of tool calls is deterministic. The graph is constructed, compiled and executed.

The implementation uses one agent with multiple tools, not multiple agents. A multi-agent supervisor pattern is future presentation material, not part of this implementation.

## 3. Architecture

```mermaid
flowchart TD
    A[Customer Question] -->|1. Submit query| B
    subgraph Agent[LangGraph Orchestration Engine]
        B[2. Inference Node: invoke LLM]
        B --> R{3. Tools requested?}
        R -->|Yes: names and arguments| C[4. Tools Node: execute selected tools]
        R -->|No| D[END: return final response]
        C -->|7. Results incorporated into message history| B
    end
    C -->|5. Invoke via LangChain MCP Adapter| E[MCP Server]
    E -->|6. Return tool results via adapter| C
    E --> F[ProductService]
    E --> G[OrderService]
    E --> H[ShipmentService]
    E --> I[PolicyService]
    F --> J[Operational Business Data]
    G --> J
    H --> J
    I --> K[Ollama Embeddings]
    I --> L[MongoDB Semantic Search]
    L --> N[Business Knowledge]
```

LangGraph invokes both nodes; neither directly invokes the other. The inference node requests tools by name and arguments, while the tools node executes those requests. Initialization (tool discovery, binding and graph compilation) precedes this runtime loop.

The graph contains two executable nodes: inference and tools. START and END are graph boundaries. Conditional routing determines whether tool execution is required or the workflow should terminate. Tool results are appended to the shared message state and supplied to subsequent inference. The recursion limit is configured as 10 in the current implementation.

### From procedural tool calling to orchestration

| Day 4 explicit coordination | Day 5 graph-based coordination |
|---|---|
| Discover MCP tools | Agent initialization discovers MCP tools |
| Invoke model and extract tool calls | Inference node |
| Invoke selected MCP tools | Tools node using ToolNode |
| Append results to messages | MessagesState updates |
| Generate customer response | Return to inference node |
| Explicit sequencing | Graph edges and conditional routing |

## 4. Incremental development: up the stack

1. Reuse Day 2 embedding and semantic search functions and Day 3 context construction.
2. Encapsulate them in PolicyService; verify directly.
3. Register retrieve_business_policies with MCP; verify remote discovery and invocation.
4. Verify that the existing agent discovers the fourth tool without any agent changes.
5. Verify autonomous policy tool selection, retrieval and response generation.
6. Verify synthesis of operational business data and business knowledge.

```mermaid
flowchart BT
    A[Embeddings and Semantic Search / Context Construction] --> B[PolicyService]
    B --> C[MCP Tool]
    C --> D[Agent Discovery and Orchestration]
```

Build it. Verify it. Integrate it. Repeat.

PolicyService retrieves and assembles context; it does not interpret policies or invoke generative inference. The agent performs response generation using the retrieved context. The direct service test uses LangChain OllamaEmbeddings indirectly, but does not use LangChain tool calling or the MCP adapter.

### Deployment evolution

Earlier Python demos ran on the host in Conda and accessed Docker-hosted Ollama and MongoDB via published ports. PolicyService now also runs inside the MCP container and uses Docker service names. Externalized OLLAMA_BASE_URL and MONGODB_URI in semantic_search.py with original host defaults preserved. Compose supplies the internal endpoints and dependencies. Host PolicyService tests passed with identical retrieval scores after the change; full Day 2–3 regression remains deferred.

Keep the implementation and regression evidence, but omit detailed environment-variable and networking code from slides. Show the architectural evolution, not every plumbing adjustment.

## 5. Dynamic discovery and Open/Closed Principle

Before: get_product, get_order, get_shipment. After: the same tools plus retrieve_business_policies.

The agent discovers tool names, descriptions and parameter schemas at initialization using the LangChain MCP adapter. It binds the discovered tools to the LLM and provides them to ToolNode. No hardcoded list of business tools is needed.

Distinguish discovery (available capabilities), selection (LLM chooses capabilities), and execution (invoke selected capabilities).

**Verified demonstration:** The newly registered MCP policy tool was discovered and successfully used by the existing agent with zero changes to its discovery logic, graph, execution logic or system prompt during the extension. This illustrates Open/Closed Principle, loose coupling, information hiding, separation of concerns and extensibility. It does not imply all future tools will work correctly without verification or behavioral changes.

Discovery was tested separately before inference and RAG. This is the meaningful additional MCP example proposed for D7-02; review presentation fit during Day 7 rather than building another example unnecessarily.

## 6. Demonstration scenarios and evidence

### Operational business data

| Scenario | Evidence | Agent execution |
|---|---|---:|
| Five pounds of dark roast coffee in stock? | PRD-001, 25 lb available | 17.44 s |
| Status of ORD-1001? | SHIPPED | 17.94 s |
| Shipment for ORD-1001? | IN_TRANSIT, UPS, TRACK-1001 | 10.84 s |
| Order status and shipment? | get_order and get_shipment selected in one inference cycle | 21.99 s |

The last scenario demonstrates multiple tool selections during one inference cycle. The trace does not establish concurrent execution.

### Business knowledge

Direct PolicyService tests retrieved the expected policy and content for return and shipping questions. Both policies ranked first in observed traces, with similarity scores 0.9193 and 0.9152 respectively. Ranking was observed, not asserted. Both tests passed again after externalizing connection settings (1.19 s total). MCP policy invocation tests passed (1.63 s total). Agent discovery test passed (1.00 s).

Customer: Can I return an unopened bag of coffee after 20 days?

The agent selected retrieve_business_policies, generated the query 'Return policy for unopened coffee bag after 20 days', received POL-001 and additional retrieved policies, then generated:

> Yes, you can return an unopened bag of coffee within 30 days of purchase. The return policy for unopened coffee bags is covered under Policy POL-001.

Correct for this scenario. Agent execution: 23.77 s. No prompt enhancement was required.

### Combined business data and knowledge — adaptive sequential tool calling

Customer: Has my order ORD-1001 shipped, and can I still cancel it?

**Runtime execution flow (actual D5-09 scenario):**

```mermaid
flowchart TD
    A[1. Initialize agent: discover four tools, bind LLM, compile graph]
    A --> B[2. Receive question: initialize message history]
    subgraph LG[LangGraph drives node execution and routing]
        B --> C[3. Inference: request get_order with ORD-1001]
        C -->|Tools requested| D[4. Tools: invoke via MCP; order status SHIPPED]
        D --> E[5. Accumulate order result in message history]
        E --> F[6. Inference: request policy for cancellation after shipment]
        F -->|Tools requested| G[7. Tools: invoke PolicyService via MCP; retrieve POL-003]
        G --> H[8. Accumulate policy result in message history]
        H --> I[9. Inference: synthesize order data and policy knowledge]
        I -->|No tools requested| J[10. END: return customer response]
    end
```

| Step | Input and output |
|---|---|
| 1 | Discover get_product, get_order, get_shipment, retrieve_business_policies; bind tools and compile graph. |
| 2 | Initialize history with system prompt and customer question. |
| 3 | LLM receives history; requests get_order with order_id ORD-1001. |
| 4 | Tools Node executes via LangChain MCP adapter, server and OrderService; receives SHIPPED. |
| 5 | LangGraph incorporates the tool result into existing message history. |
| 6 | LLM receives accumulated history; requests retrieve_business_policies with query Can I cancel an order that has been shipped? |
| 7 | Tools Node invokes MCP PolicyService; embeds query, searches MongoDB, builds policy context including POL-003. |
| 8 | LangGraph incorporates policy context alongside order information and earlier messages. |
| 9 | LLM receives complete history and generates final answer. |
| 10 | Conditional routing finds no tool requests; workflow ends. |

Steps 3, 6 and 9 execute the same Inference Node; steps 4 and 7 execute the same Tools Node. Steps 5 and 8 describe state updates, not extra nodes. Message history retains the system prompt, customer question, tool requests and tool results for subsequent inference within this invocation; it is not persistent memory. The diagram unfolds the actual loop for readability and abbreviates tool payloads.

The second query was 'Can I cancel an order that has been shipped?' It incorporates the first tool result. The sequence was not hardcoded; the existing graph accommodated the additional inference and tool cycle.

Actual final response:

> Your order ORD-1001 has been shipped. According to our cancellation policy (POL-003), once an order has shipped, you must follow the return policy and cannot cancel the order.

Correct on both counts. Agent execution: 21.71 s. This is a strong capstone demo: operational data + business knowledge, adaptive tool selection, shared state, conditional routing and synthesis.

All timings are observations from the local demo environment, not performance benchmarks.

## 7. Test inventory

| Test module | Cases passed individually |
|---|---:|
| test_fulfillment_agent.py | 1 |
| test_fulfillment_agent_scenarios.py | 3 |
| test_policy_service.py | 2 |
| test_mcp_policy_service.py | 2 |
| test_agent_tool_discovery.py | 1 |
| test_fulfillment_agent_policies.py | 1 |
| test_fulfillment_agent_combined.py | 1 |
| Total | 11 |

Agent tests verify tool selection, retrieved content and final response generation. Factual correctness of the generated responses was manually reviewed; the current assertions do not comprehensively verify semantic correctness. Tests are software, too. Keep test code clear and focused. Final full suite regression: **37/37 passed in 142.69 seconds** (26 existing Day 4 cases, 11 Day 5 cases). Initial run: 36 passed, 1 failed because test_mcp_tools.py asserted an exact set of three tools. Changed the assertion to require the original three as a subset, allowing the new policy tool. Isolated correction passed in 0.62 seconds, then the entire suite passed. No application changes were needed. Comprehensive Day 2–3 regression is still deferred to D7-03.

## 8. Implementation inventory

New:
- demo05_agents/__init__.py
- demo05_agents/fulfillment_agent.py
- services/policy_service.py
- Seven test modules listed above, under tests/.

Modified:
- compose.yaml
- demo02_embeddings/semantic_search.py
- demo04_mcp/mcp_server.py
- environment.yml
- tests/test_mcp_tools.py (extensible discovery assertion)

LangGraph 1.2.24 added to environment.yml; existing lock already contained it. Host environment verified with pip check. MCP container dependencies: mcp 1.30.0, langchain-ollama 1.2.0, pymongo 4.20.2. Docker startup and actual container-to-container policy retrieval verified. Local infrastructure only.

## 9. Presentation emphasis

- AI engineering is still software engineering.
- AI architecture is still based on core system design principles.
- A proof of concept is an excuse to reduce scope, not an excuse to abandon engineering discipline.
- Tests are software, too.
- Teach the unfamiliar through the familiar.
- Reuse, cohesion, encapsulation, abstraction, contracts, loose coupling, OCP, observability and deterministic versus probabilistic responsibilities.
- Compare local LangChain tools, MCP-decoupled tools and LangGraph orchestration. Use consistent terminology and numbered diagrams matched to explanations.
- Use the business evolution (operational data to operational data plus knowledge) and actual sequential tool trace rather than a slide for every internal development step.

## 10. Known limitations and deferred work

### Day 6 critical path

D3-BUG-01 remains open: the 40-day unopened-coffee return case retrieved the applicable 30-day policy but incorrectly responded with insufficient information rather than ineligibility. Implement deterministic business capability and verify the five established Day 3 regression scenarios. Revisit grounding instructions alongside that work as appropriate; prompt-only improvement is not evidence of a fix. No Day 5 system prompt change was made. Do not reopen Day 5 implementation unnecessarily.

### Day 7+ presentation and housekeeping backlog

- D7-04 (first): Align original abstract and outline with actual delivery; map Days 1–6 to audience-facing sections and demonstrations. Internal days need not appear in slides.
- D7-01: Streamline Day 4 LangChain buildup to MCP while preserving meaningful coverage.
- D7-02: Review dynamic MCP extension example as fulfillment of additional MCP demonstration requirement.
- D7-03 (mandatory): Convert applicable Days 1–3 demonstrations to pytest; comprehensively regress Day 2 semantic search and Day 3 RAG after Day 5 configuration changes, including original host defaults and expected demo behavior. Update affected daily notes. Existing PolicyService tests provide partial coverage only. Day 6 defect regression is not deferred.
- D7-05: Standardize regular Python file/method header comments and docstrings for Days 1–4, including existing MCP tool descriptions. No broad pytest style cleanup here.
- D7-06: Align numbered diagram elements with corresponding explanatory steps.
- D7-07: Organize tests into day subdirectories for Days 1–6 and verify discovery, imports and regression.
- D7-08: Presentation narrative and signposting, coordinated with D7-04. At each transition establish where we are, why we need the enhancement, what we are doing, and where we are going. The Day 5 issue was insufficient context, not unnecessary engineering. Preserve useful detail. Make targeted updates to affected daily notes under D7-03, D7-04 and D7-08; do not rewrite notes wholesale. Apply signposting during Day 6 development as well.

Future POC-to-production talk / AI Potpourri: JEV, agentic AI patterns (including multi-agent supervisor), harness and Crawl, Walk, Run, Scale. Keep implementation out of current scope. Include the promised introductory agentic AI patterns slide in the current talk.

## 11. Closure status

### Day 5 task completion checklist

| ID | Task | Status |
|---|---|---|
| D5-01 | Review handoff, business objective and Day 4 notes            | Complete |
| D5-02 | Verify environment and create feature branch                  | Complete |
| D5-03 | Introduce agent and LangGraph fundamentals                    | Complete |
| D5-04 | Verify LangGraph dependencies and update lock manifests       | Complete |
| D5-05 | Design minimal agent workflow                                 | Complete |
| D5-06 | Implement agent orchestration using existing MCP tools        | Complete |
| D5-07 | Verify agent-driven business inquiries                        | Complete |
| D5-08 | Integrate existing RAG capability                             | Complete |
| D5-09 | Verify knowledge-based and operational inquiries              | Complete |
| D5-10 | Capture architecture, inputs, outputs and presentation fodder | Complete |
| D5-11 | Prepare Day 5 presentation notes                              | Complete |
| D5-12 | Verification, Git workflow and Day 6 handoff                  | Complete |

**Overall completion: 11/12 tasks.**

### D5-12 detailed closure checklist

- [x] Execute full regression suite.
- [x] Correct MCP discovery assertion and verify isolated test.
- [x] Verify final full regression (37/37 passed).
- [x] Finalize presentation notes, including architecture and runtime flow.
- [x] Review implementation inventory.
- [x] Place and stage final presentation notes.
- [x] Stage and review all changes.
- [x] Commit and push feature branch.
- [x] Create and review PR.
- [x] Merge PR.
- [x] Synchronize local main and clean up branches.
- [x] Generate Day 6 handoff.
- [x] Officially close Day 5.

D5-01 through D5-11 complete. D5-12 final full pytest regression complete (37/37). Git commit, PR, merge and Day 6 handoff remain pending. Day 5 technical implementation is closed.
