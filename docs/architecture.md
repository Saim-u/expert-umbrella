# System Architecture

```text
+-----------------+       +-----------------+       +-----------------+
|   Streamlit UI  | <---> | FastAPI Backend | <---> |   ChromaDB      |
|  (User Chat)    |       | (RAG Pipeline)  |       | (Vector Store)  |
+-----------------+       +-----------------+       +-----------------+
                                  |
                                  |
                          +-----------------+
                          |    Groq LLM     |
                          | (qwen/qwen3.8)  |
                          +-----------------+
```
