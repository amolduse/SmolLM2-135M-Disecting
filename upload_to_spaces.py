from huggingface_hub import HfApi, login
import os

# Configuration
HF_USERNAME = "AmolDuse"

# 1. Model Repository (for heavy weights)
MODEL_REPO_NAME = "SmolLM2-135M-Disecting-Model"
MODEL_REPO_ID = f"{HF_USERNAME}/{MODEL_REPO_NAME}"
MODEL_FILES = ["model.pt", "model.py"] # Upload model.py here too so it's reproducible

# 2. Space Repository (for the app)
SPACE_REPO_NAME = "SmolLM2-135M-Disecting"
SPACE_REPO_ID = f"{HF_USERNAME}/{SPACE_REPO_NAME}"
SPACE_FILES = ["app.py", "model.py", "requirements.txt"] # App needs model.py to run

print(f"🚀 Preparing to deploy...")
print(f"  Model Weights -> {MODEL_REPO_ID}")
print(f"  Gradio App    -> {SPACE_REPO_ID}")

# Authenticate
print("\n🔐 Authentication Required")
print("Please enter your Hugging Face Access Token (Write permissions required).")
print("You can find it here: https://huggingface.co/settings/tokens")
token = input("Token: ").strip()

if token:
    login(token=token)
else:
    print("⚠️ No token provided. Attempting to use existing credentials...")

api = HfApi()

try:
    # ---------------------------------------------------------
    # STEP 1: Upload Model Weights
    # ---------------------------------------------------------
    print(f"\n📦 [1/2] Processing Model Repository: {MODEL_REPO_ID}")
    print("   Checking/Creating repository...")
    api.create_repo(
        repo_id=MODEL_REPO_ID,
        repo_type="model", # Important: "model" type has larger storage limits
        exist_ok=True,
        private=False
    )
    
    print("   Uploading model files (this may take a while for large files)...")
    for file in MODEL_FILES:
        if os.path.exists(file):
            print(f"   - Uploading {file}...")
            api.upload_file(
                path_or_fileobj=file,
                path_in_repo=file,
                repo_id=MODEL_REPO_ID,
                repo_type="model"
            )
        else:
            print(f"   ⚠️ Warning: {file} not found locally!")

    # ---------------------------------------------------------
    # STEP 2: Upload Space App
    # ---------------------------------------------------------
    print(f"\n🚀 [2/2] Processing Space Repository: {SPACE_REPO_ID}")
    print("   Checking/Creating repository...")
    api.create_repo(
        repo_id=SPACE_REPO_ID,
        repo_type="space",
        space_sdk="gradio",
        exist_ok=True,
        private=False
    )
    
    print("   Uploading app files...")
    for file in SPACE_FILES:
        if os.path.exists(file):
            print(f"   - Uploading {file}...")
            api.upload_file(
                path_or_fileobj=file,
                path_in_repo=file,
                repo_id=SPACE_REPO_ID,
                repo_type="space"
            )
        else:
            print(f"   ⚠️ Warning: {file} not found locally!")

    print(f"\n✅ Deployment complete!")
    print(f"   Model: https://huggingface.co/{MODEL_REPO_ID}")
    print(f"   Space: https://huggingface.co/spaces/{SPACE_REPO_ID}")

except Exception as e:
    print(f"\n❌ Error during deployment: {e}")
    print("Please check your internet connection and Hugging Face credentials.")
