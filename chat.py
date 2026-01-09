from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

MODEL_NAME = "google/flan-t5-large"

print("Loading FLAN-T5 tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
print("Tokenizer loaded.")

print("Loading FLAN-T5 model (CPU-friendly)...")
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
print("Model loaded.")

model.eval()

def chat():
    print("\nFLAN-T5 Chat Assistant")
    print("Type 'exit' to quit\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break

        prompt = f"Answer clearly and briefly:\n{user_input}"

        inputs = tokenizer(prompt, return_tensors="pt")

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=80,
                temperature=0.3,
                do_sample=False
            )

        reply = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print("Assistant:", reply, "\n")

chat()
