import numpy as np

# Function to get sentence embedding
def get_sentence_embedding(tokenizer, embedding_model, sentence):
    inputs = tokenizer(sentence, return_tensors='pt', truncation=True, padding=True)
    outputs = embedding_model(**inputs)
    # Get the embeddings of the [CLS] token, which is at index 0
    sentence_embedding = outputs.last_hidden_state[:, 0, :].detach().numpy()
    return sentence_embedding


def compute_cosine_similarity(embedding_1, embedding_2):
    # Reshape embeddings to be one-dimensional if they are two-dimensional
    embedding_1 = embedding_1.flatten()
    embedding_2 = embedding_2.flatten()

    # Compute the dot product
    dot_product = np.dot(embedding_1, embedding_2)

    # Compute the magnitudes
    magnitude_1 = np.linalg.norm(embedding_1)
    magnitude_2 = np.linalg.norm(embedding_2)

    # Compute cosine similarity
    cosine_similarity = dot_product / (magnitude_1 * magnitude_2)

    # print(f"Cosine Similarity: {cosine_similarity}")
    return cosine_similarity