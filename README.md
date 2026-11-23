---
title: AxonIQ Testing
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: docker
pinned: false
license: mit
short_description: AI-Powered MS Diagnostic Assistant
---

# AxonIQ — AI-Powered MS Diagnostic Assistant

**Testing Space** — Development and testing environment.

**Features:**
- Agentic AI chat with LangGraph + LLM
- RAG knowledge base (ChromaDB + sentence-transformers)
- JWT auth with session history
- Live risk panel

**Built by:** Dr. Avasarala (UKY) · Dr. Kadambari (NITW)

## Developer docs

- **Testing the LLM / agent part** (offline tests, terminal chat, scenario evaluation, live tests): [`TESTING_LLM.md`](TESTING_LLM.md)
- **MRI model weights, converting the training notebook's checkpoints, verifying on a real scan:** [`checkpoints/README.md`](checkpoints/README.md)
- **The notebooks the model came from:** [`training/`](training/README.md)
- Architecture: [`ARCHITECTURE.md`](ARCHITECTURE.md) · Security model: [`SECURITY.md`](SECURITY.md) · Deployment: [`README_DEPLOY_AWS.md`](README_DEPLOY_AWS.md)
