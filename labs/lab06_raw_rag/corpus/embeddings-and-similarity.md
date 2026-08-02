# Embeddings and Similarity

An embedding model maps text into a dense vector—a list of numbers that
captures semantic meaning. Passages about similar topics end up with vectors
that point in nearby directions, even when they use different words.

Cosine similarity ranks how close two embedding vectors are; higher score means
more similar. In a simple RAG search you embed the user query, compare it to
every stored chunk vector, and return the top matches above a minimum score
threshold.
