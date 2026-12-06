import numpy as np

def scaled_embedding_lookup(token_ids, embedding_matrix):
    """
    Args:
        token_ids: array-like of shape (batch_size, seq_len) with integer token ids.
        embedding_matrix: array-like of shape (vocab_size, emb_dim).

    Returns:
        Nested list of shape (batch_size, seq_len, emb_dim) with values rounded to 4 decimals.
    """
    embedding_matrix = np.asarray(embedding_matrix, dtype=np.float32)
    indices, emb_dim = embedding_matrix.shape
    scale = np.sqrt(emb_dim)
    embeddings = embedding_matrix[token_ids] * scale
    return embeddings
