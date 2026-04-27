# 🤖 MiniChatBot - Agentic RAG Chatbot

## 🚀 Overview
MiniChatBot là một chatbot sử dụng kiến trúc Agentic RAG với:
- Guardrail filtering
- Query rewriting
- Conversational memory (LangGraph)
- Vector search (ChromaDB)

## 🧠 Architecture
User → Guardrail → Retriever → Generator → Response

## ⚙️ Tech Stack
- LangGraph
- Ollama (Qwen2.5)
- HuggingFace Embeddings (bge-m3)
- ChromaDB

## ▶️ Run
```bash
python MiniChatBot.py
