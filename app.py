import gradio as gr
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from model import CustomSmolLM, ModelConfig
import os

from huggingface_hub import hf_hub_download

# Configuration
DEVICE = "cpu" # Spaces usually run on CPU unless GPU is requested
# We will host the heavy model weights in a separate Model Repository
MODEL_REPO_ID = "AmolDuse/SmolLM2-135M-Disecting-Model"
MODEL_FILENAME = "model.pt" # Using the stripped version

print("Downloading model weights from Hub...")
try:
    MODEL_PATH = hf_hub_download(repo_id=MODEL_REPO_ID, filename=MODEL_FILENAME)
    print(f"✅ Model downloaded to {MODEL_PATH}")
except Exception as e:
    print(f"⚠️ Could not download model: {e}")
    MODEL_PATH = "model.pt" # Fallback to local

print("Loading model and tokenizer...")
tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")

config = ModelConfig()
model = CustomSmolLM(config)

# Load weights
if os.path.exists(MODEL_PATH):
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict)
    print("✅ Model weights loaded successfully")
else:
    print(f"⚠️ Warning: {MODEL_PATH} not found. Running with random weights.")

model.to(DEVICE)
model.eval()

def generate_text(prompt, max_length=50, temperature=0.8):
    if not prompt:
        return "Please enter a prompt."
    
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(DEVICE)
    
    with torch.no_grad():
        for _ in range(max_length):
            outputs = model(input_ids)
            logits = outputs['logits']
            next_token_logits = logits[:, -1, :] / temperature
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_token], dim=1)
            
            if next_token.item() == tokenizer.eos_token_id:
                break
    
    return tokenizer.decode(input_ids[0], skip_special_tokens=True)

# Gradio Interface
iface = gr.Interface(
    fn=generate_text,
    inputs=[
        gr.Textbox(lines=2, placeholder="Enter your prompt here...", label="Prompt"),
        gr.Slider(minimum=10, maximum=200, value=50, step=10, label="Max Length"),
        gr.Slider(minimum=0.1, maximum=2.0, value=0.8, step=0.1, label="Temperature")
    ],
    outputs=gr.Textbox(label="Generated Text"),
    title="SmolLM2-135M Dissecting Demo",
    description="A custom implementation of SmolLM2-135M trained from scratch. Enter a prompt to see what it generates!",
    examples=[
        ["The quick brown fox"],
        ["Once upon a time"],
        ["What is English"]
    ]
)

if __name__ == "__main__":
    iface.launch()
