
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)


class AnswerGenerator:

    def __init__(
        self,
        model_name="google/flan-t5-small"
    ):

        torch.set_num_threads(2)

        print("Loading generation model...")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.model = (
            AutoModelForSeq2SeqLM.from_pretrained(
                model_name
            )
        )

        self.model.to("cpu")
        self.model.eval()

        print("Generation model loaded successfully!")

    def generate(self, question, documents):

        if not documents:
            return "Insufficient evidence"

        context = "\n".join(
            document["content"]
            for document in documents
        )

        prompt = (
            "Answer the following question using only "
            "the provided context.\n"
            "Return a short and direct answer.\n"
            "If the context is insufficient, "
            "say insufficient evidence.\n\n"
            f"Question: {question}\n\n"
            f"Context:\n{context}\n\n"
            "Answer:"
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

        with torch.inference_mode():

            outputs = self.model.generate(
                **inputs,
                max_new_tokens=64,
                do_sample=False,
                num_beams=1
            )

        answer = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        return answer.strip()


def main():

    generator = AnswerGenerator()

    question = (
        "What is the capital of India?"
    )

    documents = [
        {
            "content": (
                "India is a country in South Asia. "
                "New Delhi is the capital of India."
            )
        }
    ]

    answer = generator.generate(
        question,
        documents
    )

    print("\nQuestion:", question)

    print("Generated answer:", answer)

    print("\nGeneration test completed successfully!")


if __name__ == "__main__":
    main()
