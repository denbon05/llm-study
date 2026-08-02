# Chunking Basics

Before embeddings can be stored and searched, raw documents must be split into smaller units called chunks. A chunk is the atomic piece of text that gets one embedding vector and one citation in search results.

Fixed-size chunking with overlap reduces boundary splits between related sentences. Overlap means the end of one chunk repeats the start of the next, so a fact that straddles a cut point can still appear whole in at least one chunk. A typical starting point is 400–600 characters per chunk with 50–100 characters of overlap, tuned to your corpus and embedding model limits.

Good chunking balances recall (don't lose context) with precision (don't dilute a chunk with unrelated paragraphs). For short lab corpora, even simple character-based splitting is enough to see how retrieval quality changes when chunk size or overlap shifts.
