# =============================================================================
# embedding_density.py — (B) Semantic Density with an embedding-based semantic space
# -----------------------------------------------------------------------------
# Motivation: the paper never builds the semantic space explicitly, it only
# estimates distances through NLI. Here we use an explicit space instead:
# sentence embeddings (sentence-transformers), cosine distance, and the same
# Epanechnikov kernel with a bandwidth h:
#     d_i = (1 - cos(e*, e_i)) / h^2 (or similar scaling)   K_i = (1 - d_i) 1{d_i <= 1}
# Cheaper than NLI (M embeddings instead of M or 2M NLI passes) and gives an
# answer to "what is the influence of the NLI model / of the representation?".
# Limit to discuss: embeddings capture topical similarity, not contradiction.
#
# To implement:
#   - embed_responses(texts: list[str], model_name: str, question: str | None = None)
#         -> np.ndarray
#       Optionally prepend the question, as done for NLI.
#   - embedding_sq_distances(embeddings: np.ndarray, bandwidth: float) -> np.ndarray
#       (M, M) matrix of scaled squared distances.
#   - embedding_semantic_density_all(embeddings: np.ndarray, weights: np.ndarray,
#                                    bandwidth: float) -> np.ndarray
# =============================================================================
