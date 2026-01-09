from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

print("Starting base_model.py...")

model_name = "gpt2"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(model_name)
print("Tokenizer loaded.")

print("Loading model (this may take time on first run)...")
model = AutoModelForCausalLM.from_pretrained(model_name)
print("Model loaded.")

prompt = "Explain machine learning in simple words:"

print("Encoding input...")
inputs = tokenizer(prompt, return_tensors="pt")

print("Generating output...")
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=60,
        do_sample=True,
        temperature=0.8
    )

print("\n=== OUTPUT ===")
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
print("=== END ===")
