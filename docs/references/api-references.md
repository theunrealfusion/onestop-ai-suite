# API References

Quick reference for LLM providers, vector databases, and frameworks used in OneStop-AI-Suite.

---

## LLM Provider APIs

### OpenAI

#### Chat Completions
```python
from openai import OpenAI

client = OpenAI(api_key="your-key")

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"}
    ],
    temperature=0.7,
    max_tokens=1000,
    stream=False
)

# Streaming
stream = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Hello!"}],
    stream=True
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

#### Function Calling
```python
functions = [
    {
        "name": "get_weather",
        "description": "Get current weather",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "City name"}
            },
            "required": ["location"]
        }
    }
]

response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Weather in Paris?"}],
    functions=functions,
    function_call="auto"
)

if response.choices[0].message.function_call:
    func_name = response.choices[0].message.function_call.name
    args = json.loads(response.choices[0].message.function_call.arguments)
```

#### Embeddings
```python
response = client.embeddings.create(
    model="text-embedding-3-small",
    input="Your text here"
)
embedding = response.data[0].embedding
```

---

### Anthropic (Claude)

#### Messages API
```python
import anthropic

client = anthropic.Anthropic(api_key="your-key")

response = client.messages.create(
    model="claude-3-haiku-20240307",
    max_tokens=1000,
    messages=[
        {"role": "user", "content": "Hello!"}
    ],
    temperature=0.7
)

# With tools
tools = [
    {
        "name": "get_weather",
        "description": "Get weather for a location",
        "input_schema": {
            "type": "object",
            "properties": {
                "location": {"type": "string"}
            },
            "required": ["location"]
        }
    }
]

response = client.messages.create(
    model="claude-3-haiku-20240307",
    max_tokens=1000,
    messages=[{"role": "user", "content": "Weather in Paris?"}],
    tools=tools
)
```

#### Embeddings (Not directly available - use sentence-transformers)
```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
embedding = model.encode("Your text here")
```

---

### Google (Gemini)

#### Generate Content
```python
import google.generativeai as genai

genai.configure(api_key="your-key")
model = genai.GenerativeModel("gemini-2.0-flash-exp")

response = model.generate_content(
    "Hello!",
    generation_config=genai.GenerationConfig(
        temperature=0.7,
        max_output_tokens=1000,
    )
)

# Streaming
response = model.generate_content("Hello!", stream=True)
for chunk in response:
    print(chunk.text, end="")
```

#### Function Calling
```python
from google.generativeai import Tool, FunctionDeclaration

get_weather = FunctionDeclaration(
    name="get_weather",
    description="Get weather",
    parameters={
        "type": "object",
        "properties": {"location": {"type": "string"}},
        "required": ["location"]
    }
)

model = genai.GenerativeModel(
    "gemini-2.0-flash-exp",
    tools=[Tool(function_declarations=[get_weather])]
)

response = model.generate_content("Weather in Paris?")
```

#### Embeddings
```python
from google.generativeai import embed_content

result = embed_content(
    model="models/gemini-embedding-001",
    content="Your text here",
    task_type="RETRIEVAL_DOCUMENT"
)
embedding = result["embedding"]
```

---

## Vector Database APIs

### ChromaDB

```python
import chromadb
from chromadb.utils import embedding_functions

# Client
client = chromadb.PersistentClient(path="./chroma_db")

# With embedding function
ef = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

collection = client.get_or_create_collection(
    name="documents",
    embedding_function=ef
)

# Add
collection.add(
    documents=["doc1", "doc2"],
    metadatas=[{"source": "a"}, {"source": "b"}],
    ids=["1", "2"]
)

# Query
results = collection.query(
    query_texts=["search query"],
    n_results=5,
    where={"source": "a"}  # Optional filter
)
```

### Pinecone

```python
import pinecone

pinecone.init(api_key="your-key", environment="your-env")
index = pinecone.Index("your-index")

# Upsert
vectors = [
    {"id": "1", "values": [0.1]*1536, "metadata": {"text": "doc1"}},
    {"id": "2", "values": [0.2]*1536, "metadata": {"text": "doc2"}}
]
index.upsert(vectors=vectors)

# Query
results = index.query(
    vector=[0.15]*1536,
    top_k=5,
    include_metadata=True,
    filter={"source": "a"}  # Optional
)
```

### Qdrant

```python
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, Filter, FieldCondition, MatchValue

client = QdrantClient(url="http://localhost:6333")

# Create collection
client.create_collection(
    collection_name="documents",
    vectors_config={"size": 1536, "distance": "Cosine"}
)

# Upsert
points = [
    PointStruct(id=1, vector=[0.1]*1536, payload={"text": "doc1", "source": "a"}),
    PointStruct(id=2, vector=[0.2]*1536, payload={"text": "doc2", "source": "b"})
]
client.upsert(collection_name="documents", points=points)

# Search
results = client.search(
    collection_name="documents",
    query_vector=[0.15]*1536,
    limit=5,
    query_filter=Filter(
        must=[FieldCondition(key="source", match=MatchValue(value="a"))]
    )
)
```

### Weaviate

```python
import weaviate

client = weaviate.Client(
    url="http://localhost:8080",
    auth_client_secret=weaviate.AuthApiKey(api_key="your-key")
)

# Schema
class_obj = {
    "class": "Document",
    "properties": [
        {"name": "content", "dataType": ["text"]},
        {"name": "source", "dataType": ["string"]}
    ]
}
client.schema.create_class(class_obj)

# Add
client.data_object.create(
    data_object={"content": "doc1", "source": "a"},
    class_name="Document"
)

# Query (GraphQL)
result = client.query.get("Document", ["content", "source"]).with_near_vector({
    "vector": [0.15]*1536
}).with_limit(5).do()
```

---

## Framework APIs

### LangChain

#### LCEL (LangChain Expression Language)
```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

prompt = ChatPromptTemplate.from_template("Tell me about {topic}")
model = ChatOpenAI(model="gpt-4o-mini")
parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({"topic": "RAG"})
async for chunk in chain.astream({"topic": "RAG"}):
    print(chunk, end="")
```

#### Retrieval Chain
```python
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_template("""
Answer based on context:
{context}

Question: {input}
""")

chain = create_retrieval_chain(retriever, create_stuff_documents_chain(llm, prompt))
result = chain.invoke({"input": "What is RAG?"})
```

#### Agent (ReAct)
```python
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub

prompt = hub.pull("hwchase17/react")
agent = create_react_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

result = executor.invoke({"input": "Research quantum computing"})
```

---

### LangGraph

#### Basic Graph
```python
from langgraph.graph import StateGraph, END
from typing import TypedDict

class State(TypedDict):
    messages: list
    result: str

def node_a(state):
    return {"result": "A processed"}

def node_b(state):
    return {"result": state["result"] + " -> B"}

workflow = StateGraph(State)
workflow.add_node("a", node_a)
workflow.add_node("b", node_b)
workflow.set_entry_point("a")
workflow.add_edge("a", "b")
workflow.add_edge("b", END)

app = workflow.compile()
result = app.invoke({"messages": [], "result": ""})
```

#### With Tools
```python
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, END

tools = [tool1, tool2]
tool_node = ToolNode(tools)

def agent(state):
    response = llm_with_tools.invoke(state["messages"])
    return {"messages": [response]}

def should_continue(state):
    if state["messages"][-1].tool_calls:
        return "tools"
    return "end"

workflow = StateGraph(State)
workflow.add_node("agent", agent)
workflow.add_node("tools", tool_node)
workflow.set_entry_point("agent")
workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
workflow.add_edge("tools", "agent")

app = workflow.compile(checkpointer=MemorySaver())
result = app.invoke({"messages": [HumanMessage("Query")]}, config={"thread_id": "1"})
```

---

### RAGAS Evaluation

```python
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    context_relevancy
)
from datasets import Dataset

data = {
    "question": ["What is RAG?"],
    "answer": ["RAG combines retrieval with generation..."],
    "contexts": [["RAG is a technique that...", "It works by..."]],
    "ground_truth": ["RAG stands for Retrieval-Augmented Generation..."]
}

dataset = Dataset.from_dict(data)
result = evaluate(
    dataset=dataset,
    metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
    llm=your_llm
)

print(result)  # Shows scores for each metric
```

---

## Quick Reference Card

| Task | OpenAI | Anthropic | Google |
|------|--------|-----------|--------|
| Chat | `client.chat.completions.create()` | `client.messages.create()` | `model.generate_content()` |
| Streaming | `stream=True` | `stream=True` | `stream=True` |
| Functions | `functions=[...]` | `tools=[...]` | `tools=[Tool(...)]` |
| Embeddings | `client.embeddings.create()` | Use sentence-transformers | `embed_content()` |
| JSON Mode | `response_format={"type": "json_object"}` | Not native | `generation_config=...` |

| Vector DB | Python Client | Key Methods |
|-----------|---------------|-------------|
| ChromaDB | `chromadb.PersistentClient()` | `add()`, `query()`, `get()` |
| Pinecone | `pinecone.Index()` | `upsert()`, `query()`, `delete()` |
| Qdrant | `QdrantClient()` | `upsert()`, `search()`, `scroll()` |
| Weaviate | `weaviate.Client()` | `data_object.create()`, `query.get()` |

| Framework | Key Classes |
|-----------|-------------|
| LangChain | `ChatPromptTemplate`, `Runnable`, `AgentExecutor` |
| LangGraph | `StateGraph`, `ToolNode`, `MemorySaver` |
| RAGAS | `evaluate()`, `faithfulness`, `answer_relevancy` |