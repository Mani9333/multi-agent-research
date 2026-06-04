# Vector Databases and Retrieval

A vector database stores embeddings and supports fast nearest-neighbour search
over them. It is a key component of any retrieval system: given a query vector it
returns the most similar stored vectors, typically ranked by cosine similarity or
dot product. This is how a retriever finds the passages most relevant to a
question.

For small collections an exact search over an in-memory matrix works well and is
easy to reason about. As the number of vectors grows into the millions, exact
search becomes slow, so approximate nearest-neighbour indexes such as HNSW or IVF
are used. These trade a small amount of recall for a large speed-up, which is
usually a good tradeoff in production.

Managed vector databases such as Pinecone, Weaviate, Qdrant, and pgvector add
persistence, filtering by metadata, and horizontal scaling. Choosing one is a
tradeoff between operational simplicity, cost, and the query features an
application needs.
