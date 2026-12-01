# Day 6: Integrating Deterministic Business Logic

## Big Idea

**Use AI for reasoning. Use traditional software to enforce business rules.**

AI engineering is still software engineering.

## 1. Where Are We Going?

### Where are we?

We have a functioning AI Fulfillment Agent that uses LangGraph to orchestrate AI inference and business tool execution through MCP.

### Why are we doing this?

Retrieving the correct business policy does not guarantee that an LLM will correctly evaluate that policy.

### What are we doing?

Introducing deterministic business logic, intent recognition, execution obligations, and guardrails into the existing agent architecture.

### Where are we going?

An agent that combines the flexibility of AI reasoning with the predictability of traditional software engineering.

## 2. Revisit the RAG Demonstration

Customer request:

> Can I return unopened coffee that I purchased 40 days ago?

Applicable business policy:

- Unopened coffee may be returned within 30 days of purchase.
- Opened coffee cannot be returned.

The original RAG implementation retrieved the correct policy but incorrectly concluded that additional information was required.

| Responsibility | Result |
|---|---|
| Understand the customer question | Correct |
| Identify the applicable policy | Correct |
| Evaluate the business rule | Incorrect |

**Root Cause:** Relying on probabilistic AI reasoning to evaluate an unambiguous business rule.

## 3. Deterministic Business Logic

Separate business rule evaluation from AI reasoning.

The EligibilityService implements two business capabilities:

- Return eligibility evaluation.
- Damaged merchandise eligibility evaluation.

Business policy criteria are stored alongside natural-language policy descriptions in MongoDB.

The PolicyService retrieves authoritative eligibility criteria using an exact policy identifier rather than semantic search.

The EligibilityService has no dependencies on AI, MongoDB, MCP, or LangGraph.

### Business Decision Contract

EligibilityResult contains:

- Status
- Reason
- Policy identifier

EligibilityStatus defines four possible outcomes:

- ELIGIBLE
- NOT_ELIGIBLE
- INSUFFICIENT_INFORMATION
- INVALID_INFORMATION

An unsuccessful business outcome is not necessarily an unsuccessful software execution.

## 4. Exposing Authoritative Business Capabilities

Two additional MCP tools expose deterministic eligibility evaluation:

- evaluate_return_eligibility
- evaluate_damage_eligibility

MCP tool metadata distinguishes between:

- Informational tools
- Authoritative decision tools

Authoritative tool metadata also identifies the customer intent for which the tool is required.

The agent dynamically discovers these capabilities and derives the relationship between recognized intents and required tools.

## 5. Intent Recognition and Obligations

### Intent

What is the customer trying to accomplish?

Intent recognition uses an LLM with structured output.

### Obligations

What must the agent do before it can respond?

The agent deterministically establishes required tool execution obligations using recognized intents and MCP tool metadata.

**Intent establishes what the customer wants. Obligations establish what the agent must do.**

Intent recognition remains probabilistic. Establishing and enforcing obligations based on the recognized intent is deterministic.

### Policy Enforcement

Enforce business requirements through software rather than relying exclusively on AI prompting.

## 6. Guarded Agent Orchestration

The enhanced agent contains four LangGraph nodes:

| Node | Responsibility |
|---|---|
| Intent Recognition | Classify the request and establish obligations |
| Inference | Select tools, extract arguments, and propose responses |
| Tools | Validate eligibility inputs and execute business capabilities |
| Response Guardrail | Enforce obligations and authoritative decisions |

### Graph Flow

- START → Intent Recognition
- Intent Recognition → Inference, or Response Guardrail for unsupported requests
- Inference → Tools when tool execution is requested
- Tools → Inference
- Inference → Response Guardrail when a response is proposed
- Response Guardrail → Inference when corrective retry is required
- Response Guardrail → END when a response is accepted, composed, or safely terminated

The Input Guardrail is part of the Tools Node, not a separate graph node.

### LangGraph and Inversion of Control

LangGraph invokes registered node and conditional routing methods, supplies shared state, incorporates returned state updates, and determines the next execution step.

## 7. Input Guardrail

Deterministic business logic requires trustworthy inputs.

During testing, the LLM fabricated customer facts that were not supplied in the original request.

An EligibilityInputValidator was introduced to validate eligibility arguments before executing authoritative tools.

The validator derives supported customer facts directly from the original customer request. Missing or unrecognized facts remain unknown rather than being assumed.

Informational tool arguments are preserved.

The implementation uses deliberately limited pattern-based validation appropriate for this POC. It is not a general-purpose natural-language parser.

## 8. Response Guardrail

The Response Guardrail answers three fundamental questions:

1. Does the customer request require an authoritative business decision?
2. Did the authoritative tool execute successfully and produce that decision?
3. What response should we return based on that decision?

For informational requests, the proposed LLM response is preserved.

For eligibility requests, the guardrail verifies successful execution of the required tool and validates the returned decision contract.

The final eligibility response is composed deterministically from the authoritative result.

### Corrective Retry

If a required authoritative decision is missing, the agent receives one corrective retry opportunity.

If the obligation remains unsatisfied, the Response Guardrail returns a safe failure response.

The graph also has a bounded execution limit.

## 9. Concrete Business Example

Customer request:

> Can I return unopened coffee that I purchased 40 days ago?

Execution:

1. Recognize return eligibility intent.
2. Establish the obligation to execute the return eligibility tool.
3. Select the tool and extract customer arguments.
4. Validate the customer facts.
5. Retrieve the authoritative policy criteria.
6. Evaluate the deterministic business rule.
7. Verify the authoritative decision and compose the customer response.

Final customer response:

> You are not eligible. The purchase exceeds the 30-day return window.

## 10. Testing Strategy

Test deterministic components independently from probabilistic components.

| Test Area | Approach |
|---|---|
| EligibilityService | Deterministic business rule tests |
| PolicyService | Authoritative policy retrieval |
| Integrated eligibility | Business logic with actual stored policy criteria |
| MCP eligibility tools | Tool contracts, metadata, and execution |
| Intent recognition | Actual LLM classification and obligation establishment |
| Input Validator | Deterministic validation |
| Response Guardrail | Controlled message history and tool results |
| Guarded Fulfillment Agent | End-to-end integration |

### Verified Results

- Initial regression baseline: 37 passed.
- Business logic and policy integration: 29 passed.
- MCP eligibility: 7 passed.
- Intent recognition: 8 passed.
- Response Guardrail: 12 passed.
- Input Validator: 7 passed.
- Original agent compatibility: 11 passed.
- Final guarded agent integration: 11 passed in 189.74 seconds.

These results represent separate test executions and are not an aggregate regression result.

Full regression verification is deferred to Day 7.

### Original RAG Scenarios

All five original scenario categories were successfully exercised through the enhanced agent:

- Return after 20 days.
- Return after 30 days.
- Return after 40 days.
- Unsupported veterans discount information.
- Out-of-domain question.

The original RAG demonstration remains intact as the before example.

## 11. Prompt Engineering Lessons

Intent recognition initially misclassified two informational scenarios.

Revised instructions and few-shot examples improved the observed classification results.

An explicit insufficient-information response instruction also improved the observed handling of unsupported questions.

These improvements were empirically verified but remain probabilistic. Prompt engineering is not equivalent to deterministic enforcement.

Introduce zero-shot, one-shot, and few-shot prompting in the foundational presentation material.

## 12. Presentation Fodder

### Architecture Comparison

Compare Agent Orchestration with Guarded Agent Orchestration.

Show:

- Intent recognition and obligation establishment.
- The existing Agent Loop.
- Input validation within tool execution.
- Authoritative business decisions.
- Response enforcement.
- Corrective retry and safe failure.

Use consistent terminology, numbered architectural elements, and corresponding walkthrough steps.

Preparation day numbers must not appear in audience-facing diagrams or section titles.

### Demonstration Strategy

Run selected fast deterministic tests live.

Run one representative guarded agent scenario live, preferably the original 40-day return defect.

Show captured results for the remaining integration scenarios and full regression suite.

Do not execute the entire integration or regression suite during the presentation.

### Core Engineering Messages

- AI engineering is still software engineering.
- AI architecture is still based on core system design principles.
- Use AI for reasoning. Use traditional software to enforce business rules.
- Deterministic business logic requires trustworthy inputs and outputs.
- Guardrails can correct certain AI mistakes or fail safely.
- A proof of concept is an excuse to reduce scope, not an excuse to abandon engineering discipline.

## 13. POC Limitations and Deferred Work

- Limited natural-language input validation.
- Probabilistic intent recognition and tool selection.
- Unreliable tool execution for some incomplete customer requests.
- Broader recursion-limit exception handling.
- Production-grade validation and resilience.

An additional missing-customer-facts integration scenario was removed to preserve the original presentation scope. Successful input correction, corrective retry, and safe retry exhaustion were observed during development.

Do not imply that all possible customer requests are handled reliably.

## 14. Day 7 Presentation Preparation

Before creating slides:

- Revisit the original presentation outline, title, and abstract.
- Map implemented capabilities and demonstrations to the original presentation sections.
- Establish the final narrative and section transitions.
- Explicitly teach the Agent Loop within Agent Orchestration.
- Explicitly teach Intent, Obligations, and Policy Enforcement.
- Review for missing conceptual explanations.
- Reconcile architecture diagrams with actual implementation.
- Select and time live demonstrations.
- Complete deferred full regression verification.

Preparation milestones are not presentation sections.

**Outline first. Slides second.**