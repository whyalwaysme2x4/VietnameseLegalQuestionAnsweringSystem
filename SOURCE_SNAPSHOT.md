# Source snapshot

This repository contains the current application source, frontend, corpus files,
research notebooks, evaluation code and checkpoint-capable evaluation runners.
It is based on Bùi Văn Huy's
[Vietnamese Legal QA project](https://github.com/bhuy71/Vietnamese-Legal-QA-System-using-Agentic-RAG-and-Fine-Tuned-Language-Models).
Original author credit and existing experimental artifacts retain their attribution.
Historical outputs in source_research are not new measurements of this snapshot.

## Configuration and startup

1. Create a Python environment and install requirements.txt. Select a PyTorch
   build compatible with the operating system and GPU, as appropriate.
2. Copy .env.example to .env and fill the API key locally. The OpenAI-compatible
   route uses OPENAI_BASE_URL, OPENAI_MODEL and OPENAI_API_KEY.
3. The three minhquang24 Hugging Face repositories are private mirrors. An
   authorized HF_TOKEN is required to download them; model weights are not
   embedded in this Git repository.
4. Start Qdrant and populate the Domain_Law collection before issuing corpus
   questions. A new docker-compose volume starts empty. The corpus JSON and
   original indexing notebooks are included, but the laptop's live Qdrant volume
   and external model cache are not. Indexing must use the matching embedding,
   dimension, distance and metadata format; do not treat a fresh empty collection
   as the evaluated historical index.
5. Start the native app with uvicorn main:app --host 127.0.0.1 --port 8080.
   SQLite conversation tables are created on initialization.

## Runtime and experiment variants

The native web pipeline performs multi-query retrieval, RRF, CrossEncoder
top-5, BERT extraction, grading, generation and grounding checks. Model prompts
and pipeline logic were copied from the active checkout. The API wrapper
supports compatible providers and bounded empty-content retries.

evaluation_tools includes checkpoint and rate-limit helpers, native runners,
historical provider experiments, and Union selection experiments. These are
different experimental configurations, not a single interchangeable benchmark.
Several historical scripts refer to local runs and handoff manifests that are
not published; select and review a runner's inputs before executing it. Do not
run historical launch scripts indiscriminately. Benchmark calls consume API
quota; no benchmark or training is run by cloning this repository.

## Excluded local state

API keys, .env, authentication tokens, conversation databases, user facts, local
run/checkpoint databases, logs, virtual environments, model/training artifacts,
live Qdrant storage and private handoff material are excluded. Two old notebook
token literals were replaced with HF_TOKEN environment lookups in the published
copy; the original local notebooks are preserved. The published commit is based
on this destination repository's initial commit so secret-bearing upstream Git
history is not imported.

Reports generated locally remain separate from this source-code publication.
