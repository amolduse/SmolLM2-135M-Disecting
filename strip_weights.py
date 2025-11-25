import torch
import os

INPUT_PATH = "final.pt"
OUTPUT_PATH = "model.pt"

print(f"Loading {INPUT_PATH}...")
if not os.path.exists(INPUT_PATH):
    print(f"❌ Error: {INPUT_PATH} not found.")
    exit(1)

checkpoint = torch.load(INPUT_PATH, map_location="cpu")

# Extract only the model state dict
if 'model_state_dict' in checkpoint:
    print("Found 'model_state_dict' in checkpoint. Extracting...")
    state_dict = checkpoint['model_state_dict']
else:
    print("Checkpoint seems to be a raw state dict already.")
    state_dict = checkpoint

# Save the smaller file
print(f"Saving stripped weights to {OUTPUT_PATH}...")
torch.save(state_dict, OUTPUT_PATH)

original_size = os.path.getsize(INPUT_PATH) / (1024 * 1024)
new_size = os.path.getsize(OUTPUT_PATH) / (1024 * 1024)

print(f"✅ Done!")
print(f"Original size: {original_size:.2f} MB")
print(f"Stripped size: {new_size:.2f} MB")
print(f"Reduction: {(1 - new_size/original_size)*100:.1f}%")
