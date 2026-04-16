# run this as: python fix_tokenizer.py
from huggingface_hub import hf_hub_download
import shutil, os

MODEL_DIR = "./emotion_model_final"
FILES = ["vocab.json", "merges.txt", "tokenizer.json", "tokenizer_config.json"]

for f in FILES:
    print(f"Downloading {f}...")
    path = hf_hub_download(repo_id="roberta-base", filename=f)
    shutil.copy(path, os.path.join(MODEL_DIR, f))
    print(f"  ✅ Saved to {MODEL_DIR}/{f}")

print("\n✅ All tokenizer files ready! Now run: python app.py")