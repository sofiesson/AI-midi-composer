import torch
from transformers import T5Tokenizer
from huggingface_hub import hf_hub_download

print("Connecting to Hugging Face...")

repo_id = "amaai-lab/text2midi"
model_path = hf_hub_download(repo_id, filename="pytorch_model.bin")

tokenizer = T5Tokenizer.from_pretrained("google/flan-t5-base")

print("Success! The AI model and tokenizer are downloaded and ready.")
