# GenAI-Powered Research Assistant with MLOps (RAG + MLflow + Docker)

## Overview
This project implements an end-to-end **Retrieval-Augmented Generation (RAG)** system designed to support consulting-style research and business analysis workflows.  
The system retrieves relevant information from a document corpus using semantic search and generates context-aware answers using an open-source language model.

The project also demonstrates **MLOps best practices** by integrating **MLflow** for experiment tracking and **Docker** for reproducible execution.

---

## Problem Statement
In consulting and analytics workflows, analysts frequently rely on large document repositories (reports, guidelines, internal notes) to answer business questions.  
Manual search is time-consuming, inconsistent, and difficult to scale.

This project addresses that problem by:
- Retrieving the most relevant document context using semantic similarity
- Generating concise, grounded answers using a language model
- Tracking experiments and configurations systematically

---

## Solution Approach
The solution follows a Retrieval-Augmented Generation (RAG) architecture:

1. **Document Ingestion**
   - Text documents are loaded from a local corpus

2. **Chunking**
   - Documents are split into overlapping chunks to preserve context

3. **Embedding & Vector Search**
   - Sentence-transformer embeddings are generated
   - FAISS is used for efficient similarity search

4. **Retrieval**
   - Top-k most relevant chunks are retrieved for a given query

5. **Prompt Construction**
   - Retrieved context is injected into a structured prompt

6. **Generation**
   - An open-source LLM (FLAN-T5) generates grounded answers

7. **Evaluation**
   - A simple context-overlap metric evaluates grounding quality

8. **MLOps**
   - MLflow logs parameters, metrics, and artifacts
   - Docker ensures reproducibility

---

## Tech Stack
- **Language**: Python 3.10
- **GenAI**: HuggingFace Transformers, FLAN-T5
- **Embeddings**: Sentence-Transformers
- **Vector Store**: FAISS (CPU)
- **MLOps**: MLflow
- **Containerization**: Docker

---

## Project Structure
