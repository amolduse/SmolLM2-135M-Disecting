"""
Train a custom architecture mimicking SmolLM2-135M and verify against the official model.

SmolLM2-135M specifications:
- vocab_size: 49152
- hidden_size: 576
- num_hidden_layers: 30
- num_attention_heads: 9
- intermediate_size: 1536
- max_position_embeddings: 2048
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
import math
from typing import Optional, Tuple
from dataclasses import dataclass
import os

# Import model components from the new modular file
from model import (
    ModelConfig, 
    CustomSmolLM, 
    TransformerBlock, 
    MLP, 
    MultiHeadAttention, 
    RotaryEmbedding
)

class SimpleTextDataset(Dataset):
    """Dataset that loads from input.txt file"""
    def __init__(self, file_path, tokenizer, max_length=512, chunk_size=512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.chunk_size = chunk_size
        
        print(f"Loading data from {file_path}...")
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        print(f"Tokenizing {len(text)} characters...")
        # Tokenize entire text
        tokens = tokenizer.encode(text)
        
        # Split into chunks
        self.chunks = []
        for i in range(0, len(tokens) - chunk_size, chunk_size):
            chunk = tokens[i:i + chunk_size]
            if len(chunk) == chunk_size:
                self.chunks.append(torch.tensor(chunk, dtype=torch.long))
        
        print(f"Created {len(self.chunks)} chunks of {chunk_size} tokens each")
    
    def __len__(self):
        return len(self.chunks)
    
    def __getitem__(self, idx):
        return self.chunks[idx]


def collate_fn(batch):
    """Collate function - no padding needed since all chunks are same size"""
    input_ids = torch.stack(batch)
    return {'input_ids': input_ids, 'labels': input_ids.clone()}


def load_checkpoint(model, checkpoint_path, device='cuda'):
    """Load a saved checkpoint"""
    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✅ Loaded checkpoint from step {checkpoint['step']}")
    return model, checkpoint


def train_model(model, dataloader, tokenizer, num_steps=5000, lr=1e-4, device='cuda', 
                save_dir='checkpoints', save_every=500, test_prompt="What is English"):
    """Training loop with checkpointing and generation testing"""
    
    # Create checkpoint directory
    os.makedirs(save_dir, exist_ok=True)
    
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    
    step = 0
    epoch = 0
    total_loss = 0
    
    print(f"\nStarting training for {num_steps} steps...")
    print(f"Saving checkpoints every {save_every} steps to {save_dir}/")
    print(f"Testing generation with prompt: \"{test_prompt}\"")
    print("="*60)
    
    # Test generation before training
    test_model_generation(model, tokenizer, test_prompt, device, step=0)
    
    model.train()
    
    while step < num_steps:
        epoch += 1
        print(f"\nEpoch {epoch}")
        
        for batch_idx, batch in enumerate(dataloader):
            if step >= num_steps:
                break
            
            input_ids = batch['input_ids'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            outputs = model(input_ids, labels=labels)
            loss = outputs['loss']
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            
            optimizer.step()
            
            total_loss += loss.item()
            step += 1
            
            # Print progress
            if step % 10 == 0:
                avg_loss = total_loss / 10
                print(f"Step {step}/{num_steps} | Loss: {avg_loss:.4f}")
                total_loss = 0
            
            # Save checkpoint and test generation
            if step % save_every == 0:
                checkpoint_path = os.path.join(save_dir, f'checkpoint_step_{step}.pt')
                print(f"\n💾 Saving checkpoint to {checkpoint_path}")
                torch.save({
                    'step': step,
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': loss.item(),
                }, checkpoint_path)
                print(f"✅ Checkpoint saved!")
                
                # Test generation at this checkpoint
                model.eval()
                test_model_generation(model, tokenizer, test_prompt, device, step)
                model.train()
    
    # Save final model
    final_path = os.path.join(save_dir, 'final_model.pt')
    print(f"\n💾 Saving final model to {final_path}")
    torch.save({
        'step': step,
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss.item(),
    }, final_path)
    print(f"✅ Training complete! Final model saved.")
    
    # Final generation test
    model.eval()
    test_model_generation(model, tokenizer, test_prompt, device, step)
    
    return model


def verify_architecture(custom_model, official_model_name="HuggingFaceTB/SmolLM2-135M"):
    """
    Attempt to load custom weights into official model to verify architecture match
    """
    print("\n" + "="*60)
    print("ARCHITECTURE VERIFICATION")
    print("="*60)
    
    # Load official model
    print(f"\nLoading official model: {official_model_name}")
    official_model = AutoModelForCausalLM.from_pretrained(official_model_name)
    
    # Get state dicts
    custom_state = custom_model.state_dict()
    official_state = official_model.state_dict()
    
    print(f"\nCustom model parameters: {len(custom_state)}")
    print(f"Official model parameters: {len(official_state)}")
    
    # Compare architectures
    print("\n" + "-"*60)
    print("PARAMETER COMPARISON")
    print("-"*60)
    
    custom_keys = set(custom_state.keys())
    official_keys = set(official_state.keys())
    
    common_keys = custom_keys & official_keys
    only_custom = custom_keys - official_keys
    only_official = official_keys - custom_keys
    
    print(f"\nMatching parameters: {len(common_keys)}")
    print(f"Only in custom: {len(only_custom)}")
    print(f"Only in official: {len(only_official)}")
    
    if only_custom:
        print("\nParameters only in custom model:")
        for key in sorted(only_custom)[:10]:
            print(f"  - {key}")
        if len(only_custom) > 10:
            print(f"  ... and {len(only_custom) - 10} more")
    
    if only_official:
        print("\nParameters only in official model:")
        for key in sorted(only_official)[:10]:
            print(f"  - {key}")
        if len(only_official) > 10:
            print(f"  ... and {len(only_official) - 10} more")
    
    # Try to load weights
    print("\n" + "-"*60)
    print("WEIGHT LOADING TEST")
    print("-"*60)
    
    try:
        # Attempt strict loading
        missing, unexpected = official_model.load_state_dict(custom_state, strict=False)
        print(f"\nMissing keys: {len(missing)}")
        print(f"Unexpected keys: {len(unexpected)}")
        
        if not missing and not unexpected:
            print("\n✅ SUCCESS! Architecture matches perfectly!")
            print("Your custom architecture is correct.")
        else:
            print("\n⚠️ PARTIAL MATCH")
            print("Some parameters don't align. Check the key names above.")
            
    except Exception as e:
        print(f"\n❌ ERROR during weight loading:")
        print(f"  {str(e)}")
        print("\nArchitecture likely doesn't match.")
    
    return common_keys, only_custom, only_official


def generate_text(model, tokenizer, prompt, max_length=50, device='cuda', temperature=0.8):
    """Generate text from the model given a prompt"""
    model.eval()
    model.to(device)
    
    # Tokenize prompt
    input_ids = tokenizer.encode(prompt, return_tensors='pt').to(device)
    
    with torch.no_grad():
        for _ in range(max_length):
            # Forward pass
            outputs = model(input_ids)
            logits = outputs['logits']
            
            # Get next token logits
            next_token_logits = logits[:, -1, :] / temperature
            
            # Sample next token
            probs = F.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append to sequence
            input_ids = torch.cat([input_ids, next_token], dim=1)
            
            # Stop if we hit end of sequence
            if next_token.item() == tokenizer.eos_token_id:
                break
    
    # Decode and return
    generated_text = tokenizer.decode(input_ids[0], skip_special_tokens=True)
    return generated_text


def test_model_generation(model, tokenizer, prompt="What is English", device='cuda', step=0):
    """Test model generation and print results"""
    print("\n" + "🔮" + "="*58 + "🔮")
    print(f"MODEL GENERATION TEST - Step {step}")
    print("="*60)
    print(f"Prompt: \"{prompt}\"")
    print("-"*60)
    
    generated = generate_text(model, tokenizer, prompt, max_length=50, device=device)
    
    print(f"Generated: {generated}")
    print("="*60 + "\n")
    
    return generated


# Main execution
if __name__ == "__main__":
    print("SmolLM2-135M Training and Verification")
    print("="*60)
    
    # Configuration
    config = ModelConfig()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nUsing device: {device}")
    
    # Training hyperparameters
    NUM_STEPS = 5000
    BATCH_SIZE = 4
    LEARNING_RATE = 1e-4
    SAVE_EVERY = 500
    CHECKPOINT_DIR = 'checkpoints'
    INPUT_FILE = 'input.txt'  # Your input file
    
    # Initialize model
    print("\nInitializing custom model...")
    model = CustomSmolLM(config)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Load tokenizer
    print("\nLoading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M")
    
    # Create dataset from input.txt
    print(f"\nLoading dataset from {INPUT_FILE}...")
    try:
        dataset = SimpleTextDataset(INPUT_FILE, tokenizer, chunk_size=512)
        dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, 
                               collate_fn=collate_fn, num_workers=0)
        
        print(f"\nDataset info:")
        print(f"  - Total chunks: {len(dataset)}")
        print(f"  - Batch size: {BATCH_SIZE}")
        print(f"  - Steps per epoch: {len(dataloader)}")
        print(f"  - Total training steps: {NUM_STEPS}")
        
        # Train model
        print("\n" + "="*60)
        print("TRAINING")
        print("="*60)
        model = train_model(model, dataloader, tokenizer, num_steps=NUM_STEPS, 
                           lr=LEARNING_RATE, device=device, save_dir=CHECKPOINT_DIR, 
                           save_every=SAVE_EVERY, test_prompt="What is English")
        
        # Verify architecture
        print("\n" + "="*60)
        print("ARCHITECTURE VERIFICATION")
        print("="*60)
        model.cpu()  # Move to CPU for verification
        verify_architecture(model)
        
    except FileNotFoundError:
        print(f"\n❌ ERROR: Could not find '{INPUT_FILE}'")
        print("Please ensure you have an 'input.txt' file in the same directory.")
        print("\nCreating a sample input.txt for demonstration...")
        
        sample_text = """The quick brown fox jumps over the lazy dog. """ * 1000
        with open(INPUT_FILE, 'w', encoding='utf-8') as f:
            f.write(sample_text)
        
        print(f"✅ Created sample {INPUT_FILE}")
        print("Please replace it with your actual training data and run again.")
    
    print("\n" + "="*60)
    print("NOTES:")
    print("="*60)
    print(f"""
1. Training for {NUM_STEPS} steps with checkpoints every {SAVE_EVERY} steps
2. Checkpoints saved to '{CHECKPOINT_DIR}/' directory
3. Each checkpoint includes: model weights, optimizer state, step number
4. Final model saved as '{CHECKPOINT_DIR}/final_model.pt'
5. After training, architecture is verified against SmolLM2-135M

To resume training from a checkpoint:
    model, checkpoint = load_checkpoint(model, 'checkpoints/checkpoint_step_500.pt')
    
To use the trained model:
    model = CustomSmolLM(config)
    model.load_state_dict(torch.load('checkpoints/final_model.pt')['model_state_dict'])
    """)