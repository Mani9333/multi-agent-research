# AI Agents and Orchestration

An AI agent is a system that uses a language model to decide which actions to
take, executes those actions with tools, observes the results, and repeats until
a goal is met. The core loop is often described as reason, act, and observe. Tools
give the model the ability to affect the outside world: searching, reading and
writing files, calling APIs, or running code.

Multi-agent systems split a task across several specialised agents that
collaborate — for example a planner that decomposes a goal, researchers that
gather evidence, a writer that produces output, and a critic that reviews it.
Orchestration frameworks such as LangGraph model this collaboration as a graph of
nodes and edges, which makes the control flow explicit and easy to inspect.

The main benefits of an agentic approach are flexibility and the ability to
handle open-ended tasks. The tradeoffs are cost, latency, and reliability:
because each step calls a model, errors can compound, so budgets, guardrails, and
human-in-the-loop checkpoints are common in real-world applications.
