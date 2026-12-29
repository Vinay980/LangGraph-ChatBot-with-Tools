# LangGraph Chatbot with Tools

A hands-on Google Colab project that demonstrates how to build a tool-calling chatbot with **LangGraph**, **LangChain**, and **Groq**. The chatbot maintains a message state, decides when a tool is needed, executes the selected tool, and sends the tool result back to the language model to produce a response.

[![Open in Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Vinay980/LangGraph-ChatBot-with-Tools/blob/main/LangGraph_ChatBot_with_Tools.ipynb)

## Project Overview

This notebook explores the core tool-calling loop in LangGraph:

1. A user sends a message.
2. The chatbot node invokes a Groq-hosted chat model with the available tools.
3. LangGraph checks whether the model requested a tool.
4. If a tool call is present, the tools node executes it.
5. The tool result is added to the conversation state and passed back to the chatbot.
6. The chatbot returns a final response when no further tool call is required.

The current graph is a compact learning example focused on a single chatbot node and a tool-execution node. It is not a multi-agent system.

## Architecture

```mermaid
flowchart TD
    A([Start]) --> B[Chatbot Node]
    B --> C{Tool call requested?}
    C -- Yes --> D[Tools Node]
    D --> B
    C -- No --> E([End])
```

## Tech Stack

| Technology | Purpose |
| --- | --- |
| Python | Main programming language |
| LangGraph | Stateful chatbot workflow and conditional routing |
| LangChain | Chat model and tool abstractions |
| Groq | Hosted inference for the chat model |
| Wikipedia | External knowledge lookup tool |
| arXiv Python client | Research-paper search function explored in the notebook |
| Google Colab | Notebook-based development environment |

## Tools

### Wikipedia search

The notebook creates a Wikipedia tool using `WikipediaAPIWrapper` and `WikipediaQueryRun`. It is included in the `tools` list and bound to the chat model, so the chatbot can request a Wikipedia lookup when appropriate.

### arXiv paper search

The notebook also defines a custom LangChain tool named `search_arxiv` using the `arxiv` Python package. It returns a paper title, authors, a short summary, and the paper URL.

**Current implementation note:** `search_arxiv` is tested independently in the notebook, but it is not added to the `tools` list. Therefore, the chatbot graph currently has access to the Wikipedia tool only. To enable arXiv inside the graph, add it to the list, for example:

```python
tools = [wiki_tool, search_arxiv]
```

## LangGraph Components Used

- **State:** A typed state containing the conversation's `messages`.
- **add_messages:** A reducer that appends new messages and handles message updates.
- **StateGraph:** Defines the chatbot workflow.
- **Chatbot node:** Calls the language model with the current conversation.
- **ToolNode:** Executes tool calls requested by the model.
- **tools_condition:** Routes execution to the tools node when the latest AI message contains tool calls; otherwise, the graph finishes.
- **Conditional edge:** Connects the chatbot to the appropriate next step.
- **Loop:** Sends tool results back to the chatbot so it can formulate a user-facing answer.

## Setup and Run

### 1. Open the notebook

Open the project directly in Google Colab using the badge above.

### 2. Install dependencies

The notebook installs the main packages. You can also install them in a Colab cell:

```bash
%pip install -q -U langgraph langchain langchain-core langchain-groq langchain-community arxiv wikipedia
```

### 3. Configure your Groq API key

Create a Groq API key in your Groq account and store it in Colab Secrets under the name `GROQ_API_KEY`. Grant the notebook access to the secret.

The notebook reads the key with:

```python
from google.colab import userdata

groq_api_key = userdata.get("GROQ_API_KEY")
```

Never hard-code or commit an API key to the repository.

### 4. Configure the chat model

The notebook uses `ChatGroq` with the model identifier configured in the notebook. Check the current Groq model catalogue and replace the identifier if that model is no longer available to your account.

```python
from langchain_groq import ChatGroq

llm = ChatGroq(
    model="qwen/qwen3.8-27b",
    groq_api_key=groq_api_key,
    temperature=0.3,
)
```

### 5. Run the notebook

Run the cells from top to bottom. Test a general question and a question that may benefit from Wikipedia lookup, then inspect the messages printed by the graph.

## Example

A sample notebook interaction starts with a greeting and then asks:

> What is RLHF?

The model can decide whether to answer directly or call the connected Wikipedia tool. The tool response is returned to the model, which then generates the final answer.

## Repository Structure

```text
LangGraph-ChatBot-with-Tools/
├── LangGraph_ChatBot_with_Tools.ipynb
└── README.md
```

## Learning Outcomes

By working through this notebook, you can understand:

- How to define a message-based state for a LangGraph application.
- How to bind tools to a chat model.
- How to execute model-requested tools with `ToolNode`.
- How conditional routing works with `tools_condition`.
- How a chatbot-tool loop works in a stateful graph.
- How to expose an external information source to an LLM.

## Current Scope and Possible Improvements

This repository is a learning notebook rather than a production-ready chatbot. Possible next steps include:

- Add the custom arXiv tool to the graph's active tool list.
- Add input validation and clearer error handling for tool failures.
- Add conversation persistence with a LangGraph checkpointer.
- Add a user interface with Streamlit or a web frontend.
- Add tests for tool execution and graph routing.
- Add configuration validation and dependency pinning for reproducible runs.

## Author

**Vinay Kumar Mahto**

- GitHub: [Vinay980](https://github.com/Vinay980)
- Portfolio: [vinaykumarmahto.vercel.app](https://vinaykumarmahto.vercel.app)

---

If you find this project useful, feel free to ⭐ the repository.
