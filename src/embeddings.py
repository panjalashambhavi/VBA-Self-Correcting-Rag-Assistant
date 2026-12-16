
import numpy as np
import torch
from sentence_transformers import SentenceTransformer


class EmbeddingModel:

    def __init__(
        self,
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    ):

        torch.set_num_threads(2)

        print("Loading embedding model...")

        self.model = SentenceTransformer(
            model_name,
            device="cpu"
        )

        self.model.max_seq_length = 256

        print("Embedding model loaded successfully!")


    def encode(self, texts):

        if isinstance(texts, str):
            texts = [texts]

        embeddings = self.model.encode(
            texts,
            batch_size=16,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        return np.asarray(
            embeddings,
            dtype=np.float32
        )


if __name__ == "__main__":

    model = EmbeddingModel()

    texts = [
        "Artificial intelligence is a field of computer science.",
        "Machine learning is a subset of artificial intelligence.",
        "The weather is sunny today."
    ]

    embeddings = model.encode(texts)

    print("\nEmbedding shape:", embeddings.shape)

    similarity = embeddings @ embeddings.T

    print("\nCosine similarity matrix:")
    print(similarity)

    print("\nEmbedding test completed successfully!")
