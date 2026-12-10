# Getting Started with Agentic AI

## A Developer's Guide to Building AI Agents

**Tom Marrs**
Colorado Springs Open Source Users Group (CSOSUG)
December 9, 2026

This repository accompanies the presentation *Getting Started with Agentic AI: A Developer's Guide to Building AI Agents*. It demonstrates how to progressively build an AI agent using familiar software engineering principles and locally hosted, open-weight models.

**AI engineering is still software engineering.**

## The Caffeinated Moose

The Caffeinated Moose is a fictional online specialty coffee retailer. Throughout the demonstrations, we build an AI Fulfillment Assistant that can answer customer questions about products, inventory, orders, shipments and business policies, and evaluate return and damaged merchandise eligibility.

Each demonstration introduces a capability that addresses a limitation of the preceding implementation. Earlier examples are intentionally retained so that developers can follow the architectural progression.

| Section | Topic | Capability |
| --- | --- | --- |
| 1 | LLM Foundations | Natural-language inference, prompts, structured output and validation |
| 2 | Embeddings and Semantic Search | Retrieve relevant business knowledge |
| 3 | Retrieval-Augmented Generation (RAG) | Generate answers grounded in retrieved policies |
| 4 | Tool Calling and Model Context Protocol (MCP) | Access operational business capabilities |
| 5 | Agent Orchestration with LangGraph | Dynamically select, execute and combine capabilities |
| 6 | Integrating Deterministic Business Logic | Enforce authoritative business decisions through guardrails |

## Architecture and Technology Stack

The Python application and tests run on the host. Docker Compose runs Ollama, MongoDB and the MCP server locally. No cloud account, external LLM API key or Kubernetes cluster is required.

| Technology | Responsibility |
| --- | --- |
| Python 3.13.5 and Conda | Application development environment |
| Ollama | Local model runtime |
| IBM Granite 4 (`granite4:3b`) | Generative inference, structured output and tool selection |
| Nomic (`nomic-embed-text:v1.5`) | Text embeddings (768 dimensions) |
| MongoDB Atlas Local | Policy storage and vector search |
| Pydantic | Business models, structured output and validation |
| LangChain | Model integration and tool abstractions |
| MCP / FastMCP | Discovery and invocation of business capabilities |
| LangGraph | Stateful agent orchestration |
| pytest | Demonstrations and automated verification |

The final guarded agent separates probabilistic intent recognition and inference from deterministic input validation, business rule evaluation and response enforcement.

## Prerequisites

- Git
- Conda (for example, Anaconda or Miniconda)
- Docker with Docker Compose
- Internet access for the initial dependency, container image and model downloads
- Sufficient memory and disk space for the containers and models

The reference implementation was developed and tested on an Intel Mac with 64 GB RAM and an 8 GB Docker Desktop memory allocation. These are reference settings, not minimum hardware requirements. Other operating systems and processor architectures have not been independently verified. Inference speed depends on the available hardware and runtime configuration.

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/tmarrs/getting-started-with-agentic-ai.git
cd getting-started-with-agentic-ai/caffeinated-moose
```

Run the remaining application commands from the `caffeinated-moose/` directory.

### 2. Create the Python Environment

```bash
conda env create -f environment.yml
conda activate caffeinated-moose
python --version
python -m pip check
```

`environment.yml` specifies Python 3.13.5 and the pinned direct Python package dependencies.

`environment.lock.yml` records the exported reference environment, including transitive dependencies and platform-specific Conda builds. It is provided for reference and is not a cross-platform lockfile. Use `environment.yml` for the standard installation.

### 3. Start the Infrastructure

Ensure Docker is running, then execute:

```bash
docker compose config --quiet
docker compose up -d
```

Docker Compose starts the following services:

| Service | Host endpoint | Image |
| --- | --- | --- |
| Ollama | `http://127.0.0.1:11434` | `ollama/ollama:0.40.18` |
| MongoDB | `mongodb://127.0.0.1:27017/?directConnection=true` | `mongodb/mongodb-atlas-local:8.0.6` |
| MCP server | `http://127.0.0.1:8000/mcp` | `python:3.13-slim` |

The `ollama-init` service automatically downloads the Granite and Nomic models. The MCP server installs its Python dependencies and starts automatically; no separate manual server startup is required.

The first startup may take several minutes. Check the services before running the demonstrations:

```bash
docker compose ps -a
docker compose logs ollama-init
docker compose logs mcp-server
docker compose exec ollama ollama list
docker compose exec mongodb mongosh --quiet --eval 'db.runCommand({ping: 1})'
```

Verify that the three runtime services are running, that MongoDB responds to the ping, that both required models appear in the Ollama model list and that the MCP server has completed startup. The `ollama-init` service is a one-shot initialization service and is expected to exit successfully rather than remain running.

Named Docker volumes retain downloaded models and MongoDB data across ordinary container restarts.

### 4. Initialize the Business Knowledge

```bash
python demo02_embeddings/policy_ingestion.py
```

The ingestion script reads `data/policies.json`, generates embeddings with Nomic, and stores the policies and embeddings in the `caffeinated_moose.policies` MongoDB collection. It automatically creates the `policy_vector_index` and waits for the index to become queryable.

The script can be rerun to update existing policies without creating duplicate policy records. It does not perform full synchronization or remove policies deleted from the source file.

Products, orders and shipments are supplied through local JSON fixtures in `data/`. They do not require a separate database ingestion step.

## Running the Demonstrations

The examples are organized in the order presented in the talk. The following pytest commands display intermediate results, including inferred arguments, tool calls and generated answers where the tests provide those diagnostics.

### 1. LLM Foundations

Explore native Ollama inference, system prompts, LangChain, structured output and deterministic validation.

```bash
python -m pytest -v -s tests/test_llm_inference.py tests/test_order_validation.py
```

Source: `demo01_llm/`

### 2. Embeddings and Semantic Search

Explore semantic similarity and retrieval of relevant business policies.

```bash
python -m pytest -v -s tests/test_semantic_similarity.py tests/test_semantic_search.py
```

Source: `demo02_embeddings/`

A standalone semantic search example:

```bash
python demo02_embeddings/semantic_search.py "Can I send back the coffee I bought last week?"
```

### 3. Retrieval-Augmented Generation (RAG)

Compare answers generated with and without business knowledge and explore the limitations of prompt engineering.

```bash
python -m pytest -v -s tests/test_rag.py
```

Source: `demo03_rag/`

A standalone grounded RAG example:

```bash
python -m demo03_rag.grounded_rag 'How much does standard shipping cost for a $25 order?'
```

### 4. Tool Calling and MCP

Explore local tool calling, MCP tool discovery and remote invocation, and integrated LLM-driven MCP tool calling.

```bash
python -m pytest -v -s tests/test_integrated_tool_calling.py tests/test_mcp_tools.py tests/test_integrated_mcp_tool_calling.py
```

Source: `demo04_tools/` and `demo04_mcp/`

### 5. Agent Orchestration with LangGraph

Explore dynamic tool discovery, agent orchestration, and combining operational business data with retrieved business knowledge.

```bash
python -m pytest -v -s tests/test_agent_tool_discovery.py tests/test_fulfillment_agent.py tests/test_fulfillment_agent_policies.py tests/test_fulfillment_agent_combined.py
```

Source: `demo05_agents/`

The combined business capabilities example asks whether order `ORD-1001` has shipped and whether it can still be cancelled. The agent uses operational order data and the applicable cancellation policy to generate its response.

### 6. Integrating Deterministic Business Logic

Explore intent recognition, execution obligations, eligibility input validation, authoritative business decisions and response guardrails.

```bash
python -m pytest -v -s tests/test_intent_recognition.py tests/test_eligibility_input_validator.py tests/test_response_guardrail.py
```

Run the guarded agent's 40-day return scenario:

```bash
python -m pytest -v -s 'tests/test_guarded_fulfillment_agent.py::test_authoritative_decision[return-40-days]'
```

Source: `demo06_guardrails/`, `business/` and `services/`

The earlier RAG implementation retrieves the correct 30-day return policy but can incorrectly conclude that there is insufficient information to evaluate a 40-day return. The guarded agent delegates eligibility evaluation to deterministic business logic and constructs its final eligibility response from the authoritative result.

## Running the Full Regression Suite

With the infrastructure running and business policies initialized:

```bash
python -m pytest -v
```

The project closeout regression on December 10, 2026, produced:

```text
130 passed, 1 xfailed in 716.64s (0:11:56)
```

The expected failure (`XFAIL`) is `test_rag.py::test_return_correct_answer`, associated with D3-BUG-01. This is intentionally retained in the earlier RAG demonstration to illustrate that grounding does not guarantee correct reasoning. The corresponding guarded agent scenario passes.

Some tests invoke actual models rather than mocks. Execution time and generated responses can vary. The regression result is an observed baseline, not a guarantee of identical results on every machine or invocation.

## Repository Structure

```text
getting-started-with-agentic-ai/
├── README.md
├── LICENSE
├── slides/
└── caffeinated-moose/
    ├── compose.yaml
    ├── environment.yml
    ├── environment.lock.yml
    ├── business/
    ├── data/
    ├── demo01_llm/
    ├── demo02_embeddings/
    ├── demo03_rag/
    ├── demo04_tools/
    ├── demo04_mcp/
    ├── demo05_agents/
    ├── demo06_guardrails/
    ├── services/
    └── tests/
```

## Troubleshooting

| Issue | Check |
| --- | --- |
| Python import or dependency errors | Activate the `caffeinated-moose` Conda environment and run `python -m pip check`. Run application commands from the application directory. |
| Ollama model unavailable | Check `docker compose logs ollama-init` and `docker compose exec ollama ollama list`. |
| MongoDB connection failure | Check container status and the MongoDB ping. The host connection uses `127.0.0.1` with `directConnection=true`. |
| Missing policies or vector search index | Run `python demo02_embeddings/policy_ingestion.py` and verify successful completion. |
| MCP connection failure | Check `docker compose logs mcp-server` and run `python -m pytest -v -s tests/test_mcp_tools.py`. |
| Slow inference | Initial model loading may be slow. Subsequent requests may benefit from a warm model. |

The default configuration is intended for local development. The MCP container uses Docker service names for internal connections to Ollama and MongoDB. These are configured through `OLLAMA_BASE_URL` and `MONGODB_URI` in `compose.yaml`.

## Stopping the Infrastructure

```bash
docker compose down
conda deactivate
```

This stops the containers while retaining the named volumes. Avoid `docker compose down -v` unless you intentionally want to delete the downloaded models and stored database contents.

## Presentation Materials

The presentation materials are located in the [`slides/`](slides/) directory.

## Scope and Known Limitations

This project is an educational proof of concept, not a production-ready fulfillment application. It uses fictional business data and does not perform actual customer transactions.

- Model inference, intent recognition and tool selection remain probabilistic.
- Semantic similarity does not guarantee relevance, and grounding does not guarantee correct reasoning.
- Eligibility input validation deliberately supports a limited range of natural-language expressions.
- Guardrails enforce defined obligations and authoritative results but do not guarantee that all possible requests will be handled correctly.
- The infrastructure is configured for local use, with localhost port bindings and without production authentication, security hardening or operational resilience.
- Model tags and some container dependencies may change; the supplied configuration does not guarantee bit-for-bit reproducibility.

A proof of concept is an excuse to reduce scope, not an excuse to abandon engineering discipline.

## License

The repository is licensed under the [Apache License, Version 2.0](LICENSE).

Third-party libraries, container images and models are subject to their respective licenses.

Copyright © 2026 Tom Marrs.
