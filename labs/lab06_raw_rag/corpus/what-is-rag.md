# What Is RAG?

Retrieval-Augmented Generation (RAG) connects a language model to an external knowledge base. When a user asks a question, the system searches that base for relevant passages and inserts them into the prompt before the model generates an answer.

RAG retrieves relevant passages into the prompt at query time; it does not change model weights. The underlying LLM stays frozen—only the context window changes based on what was retrieved. This makes RAG a practical way to ground answers in course notes, documentation, or any corpus you control without retraining.

In Hexlet's lab06_raw_rag exercise, you build this retrieval step yourself: chunk markdown files, embed them, store vectors locally, and run cosine search at query time. The pattern is the same whether the corpus is three files or three thousand.
