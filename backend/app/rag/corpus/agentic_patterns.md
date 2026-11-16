# LangGraph core concepts

LangGraph is a library for building stateful, multi-step applications with LLMs.
An application is described as a graph: nodes are ordinary Python functions that
read and write a shared state object, edges declare what runs next, and
conditional edges choose a branch at runtime.

The state is a typed dictionary. Each node returns a partial update, which is
merged into the state by a reducer. `add_messages` is the most common reducer:
it appends new messages instead of replacing the list, which is what keeps a
conversation history coherent.

A checkpointer persists the state after every step, keyed by a `thread_id`.
That single feature unlocks several production behaviours: resuming a run after
a crash, replaying a conversation, pausing for human review, and keeping
short-term memory per user session without a database of your own.

Compiling a graph validates the structure and produces a runnable object with
`invoke`, `ainvoke`, `stream` and `astream`. Because nodes are plain functions,
each step can be unit tested without a network call.

# Agentic workflow patterns

Prompt chaining decomposes a task into a fixed sequence of model calls. Each
call gets a narrow job, for example outline then draft then polish. Chaining
trades latency for quality and makes each intermediate artefact inspectable.

Routing classifies the input first, then dispatches it to a specialised prompt
or model. A support bot might route billing questions to one branch and
technical questions to another. Routing keeps prompts small and focused.

Parallelisation runs independent subtasks at the same time and merges the
results. Three analyses that each take two seconds finish in roughly two
seconds instead of six. The merge step is where you decide how to reconcile
conflicting outputs.

The orchestrator-worker pattern adds a planner: the orchestrator decomposes the
request into subtasks, workers execute them in parallel, and a synthesiser
combines the fragments into one answer. It scales better than a single prompt
for long, multi-part deliverables.

# Tool calling

Tool calling lets the model return a structured request instead of prose: a
tool name plus JSON arguments. The runtime validates the arguments against the
tool schema, executes the function, and feeds the result back as a tool
message. The model then produces either a final answer or another tool call.

The loop is bounded. A maximum iteration count prevents a model from calling
tools forever, and every tool call should be logged with its arguments and
result so failures are debuggable.

Tools should follow the principle of least privilege. A read-only SQL tool
parses the statement to reject anything that is not a SELECT and opens the
database in read-only mode. Side-effecting tools such as sending email or
moving money should require explicit human approval rather than trusting the
model's judgement.

# Memory: short term and long term

Short-term memory is the conversation itself. With LangGraph a checkpointer
stores the message list per thread, so the next turn starts with full context
without the client resending history.

Long-term memory is different: it holds durable facts about a user across
threads and across sessions. A common pattern is to extract structured facts
(for example the user's name, role or preferences) after each turn, store them
in a key-value store, and inject a compact summary into the system prompt on
future turns.

Injecting everything is a mistake. Memory should be selective, deduplicated,
and capped, otherwise the prompt grows without bound and stale facts start
contradicting fresh ones. Users also need a way to inspect and delete what is
stored.

# Human in the loop and guardrails

Human in the loop turns an irreversible action into a decision point. In
LangGraph, a node calls `interrupt(payload)`; the graph stops, the state is
checkpointed, and the payload is shown to the user. When the user responds, the
caller resumes with `Command(resume=value)` and the node continues from the same
point. Only nodes that need approval should interrupt.

Guardrails are the other half of control. Input guardrails detect prompt
injection ("ignore previous instructions"), enforce length limits, and redact
personally identifiable information before the model sees it. Output guardrails
scan the generated text for leaked secrets, policy violations, or unverified
claims.

Defence in depth matters: a guard that only inspects the prompt is bypassed by
encoding tricks, and a guard that only inspects the output is bypassed before it
runs. Combine input checks, output checks, tool allow-lists, and an audit log.

# Evaluating an LLM application

Evaluation needs a golden set: a fixed list of inputs with expected properties.
Because generation is non-deterministic, exact string matching is rarely useful.
Instead assert on properties: the answer contains the computed number, the RAG
answer cites at least one retrieved source, the guardrail blocks an injected
prompt, the approval flow pauses before the side effect.

Track latency and cost alongside quality. A technique that improves accuracy
but triples the token bill is a product decision, not an automatic win. Run the
same suite against the mock model in CI and against the real provider before a
release.

Structured output deserves its own check: define a schema, ask the model for
JSON matching it, validate with a parser, and retry once with the validation
error attached when parsing fails. That retry turns a brittle prompt into a
reliable contract.
