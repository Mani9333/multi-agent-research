# Retrieval-Augmented Generation

## Definition and overview

Retrieval-augmented generation (RAG) is an approach that combines a language
model with an external knowledge source. Rather than relying only on parameters
learned during training, a RAG system retrieves relevant documents at query time
and conditions the model's generation on them. This grounds answers in specific,
citable evidence and lets the knowledge base change without retraining the model.

## Key components and how it works

A RAG system has four key components: a document store, an embedding model, a
retriever, and a generator. During ingestion, documents are split into chunks and
each chunk is embedded into a vector. When a question arrives, the retriever
embeds the query, finds the nearest chunks by similarity, and passes them to the
generator (the language model), which writes an answer that cites the retrieved
context. The quality of retrieval usually matters more than the choice of model.

## Benefits, limitations, and tradeoffs

The benefits of RAG are grounding, freshness, and attribution: answers are tied
to real sources, the knowledge base can be updated instantly, and every claim can
be traced back to a document. The main limitations and tradeoffs are that answer
quality is capped by retrieval quality, long or noisy context can distract the
model, and maintaining a good index adds operational cost. Poor chunking or weak
embeddings are the most common failure modes.

## Real-world applications

Real-world applications of retrieval-augmented generation include customer-support
assistants grounded in a help center, internal knowledge-base search over wikis
and documentation, legal and medical question answering with citations, and coding
assistants that ground answers in a specific repository. In each case, attribution
and the ability to update knowledge quickly are the deciding factors.
