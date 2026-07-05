import sys
import io
import json
import datasets
import requests
from datasets import load_dataset, Image
from tqdm import tqdm
# !!! FIX 1: Use the standard DataLoader from torch !!!
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, losses, InputExample
from huggingface_hub import HfApi, HfFolder
from PIL import Image as PILImage
import pandas as pd
import torch
import os

# --- Configuration ---
DATASET_ID = "philipp-zettl/mtg_cards-2025-04-04"
BASE_MODEL_NAME = 'clip-ViT-B-32'
#BASE_MODEL_NAME = 'openai/clip-vit-base-patch16'
HUB_MODEL_NAME = "philipp-zettl/MTGEmb-small"
EPOCHS = 3
BATCH_SIZE = 64
LEARNING_RATE = 2e-5
NUM_EXAMPLES_TO_TRAIN = 50000000
# ---------------------

def check_hub_login():
    """
    Checks if the user is logged into the Hugging Face Hub.
    Prompts for login if not.
    """
    if not HfFolder.get_token():
        print("---")
        print("You are not logged into the Hugging Face Hub.")
        print("Please login to push the model.")
        print("You can login by running: `huggingface-cli login` in your terminal.")
        print("Or, enter your token here to login:")
        from huggingface_hub import login
        login()
    else:
        print("Logged into Hugging Face Hub.")


def unroll_generator(dataset, max_samples=NUM_EXAMPLES_TO_TRAIN, name_only=True):
    """
    A generator function to "unroll" the dataset.
    Yields InputExample objects containing (image, text) pairs.
    """
    cur_samples = 0
    pbar = tqdm(dataset, total=max_samples)
    for example in pbar:
        try:
            data = json.loads(example['data'])
        except (json.JSONDecodeError, TypeError):
            print(f"Skipping bad data: {example.get('data')}")
            continue

        # --- Process Card 1 ---
        image_1_url = example['image_1']
        name_1 = data.get('name', [None])[0]
        oracle_1 = data.get('details.oracle_text', [None])[0]
        # --- Process Card 2 ---
        image_2_url = example['image_2']
        name_2 = data.get('name', [None, None])[1] if len(data.get('name', [])) > 1 else None
        oracle_2 = data.get('details.oracle_text', [None, None])[1] if len(data.get('details.oracle_text', [])) > 1 else None

        if name_1 == name_2:
            continue

        if image_1_url:
            # The 'requests' library is slow. We let 'datasets' handle this
            # by passing the URL. But for InputExample, we need the PIL image.
            # Let's fetch it.
            try:
                img1 = image_1_url#PILImage.open(requests.get(image_1_url, stream=True).raw).convert("RGB")

                if name_1:
                    cur_samples += 1
                    pbar.update(1)
                    yield InputExample(texts=[name_1, img1], # text
                                       label=1)   # image

                if not name_only:
                    if oracle_1:
                        cur_samples += 1
                        pbar.update(1)
                        yield InputExample(texts=[oracle_1, img1], label=1)    # image
                    if name_1 and oracle_1:
                        cur_samples += 1
                        pbar.update(1)
                        yield InputExample(texts=[oracle_1, name_1], label=1)    # image

            except Exception as e:
                print(f"Skipping image (fetch failed): {image_1_url}, Error: {e}")



        if image_2_url:
            try:
                img2 = image_2_url#PILImage.open(requests.get(image_2_url, stream=True).raw).convert("RGB")

                if name_2:
                    cur_samples += 1
                    pbar.update(1)
                    yield InputExample(texts=[name_2, img2], # text
                                       label=1)   # image
                    if img1:
                        cur_samples += 1
                        pbar.update(1)
                        yield InputExample(texts=[name_2, img1], # text
                                           label=0)    # image
                if not name_only:
                    if oracle_2:
                        cur_samples += 1
                        pbar.update(1)
                        yield InputExample(texts=[oracle_2, img2], # text
                                           label=1)    # image
                        if img1:
                            cur_samples += 1
                            pbar.update(1)
                            yield InputExample(texts=[oracle_2, img1], # text
                                               label=0)    # image

                    if name_2 and oracle_2:
                        cur_samples += 1
                        pbar.update(1)
                        yield InputExample(texts=[oracle_2, name_2], label=1)    # image
                    
                    if name_1:
                        cur_samples += 1
                        pbar.update(1)
                        yield InputExample(texts=[name_1, img2], # text
                                           label=0)   # image
                    if oracle_1:
                        cur_samples += 1
                        pbar.update(1)
                        yield InputExample(texts=[oracle_1, img2], label=0)    # image
                if img1 and img2:
                    cur_samples += 2
                    pbar.update(2)
                    yield InputExample(texts=[img1, img2], label=0)
                    yield InputExample(texts=[name_1, name_2], label=0)

            except Exception as e:
                print(f"Skipping image (fetch failed): {image_2_url}, Error: {e}")

        if cur_samples >= max_samples:
            break

def main():
    print(f"Starting training for {HUB_MODEL_NAME}...")
    
    check_hub_login()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # --- 1. Load and Preprocess Dataset ---
    print(f"Loading raw dataset '{DATASET_ID}'...")
    raw_dataset = load_dataset(DATASET_ID, split='train', streaming=True)

    print("Unrolling dataset into InputExample list...")
    # Use .take() for streaming dataset
    train_examples = list(unroll_generator(raw_dataset.take(NUM_EXAMPLES_TO_TRAIN), name_only=True))
    print(f"Dataset preprocessed. Total examples: {len(train_examples)}")
    
    # --- 2. Initialize Model ---
    print(f"Loading base model '{BASE_MODEL_NAME}'...")
    model = SentenceTransformer(BASE_MODEL_NAME, device=device)

    # --- 3. Setup Dataloader and Loss ---
    print("Setting up Dataloader and Loss function...")
    
    train_dataloader = DataLoader(
        train_examples,
        batch_size=BATCH_SIZE,
        shuffle=True
    )
    
    # !!! FIX 3: Use ContrastiveLoss !!!
    # This loss is designed for (item_A, item_B, label)
    # The model will correctly process text and images from the 'texts' field.
    train_loss = losses.ContrastiveLoss(model)

    # --- 4. Train the Model ---
    warmup_steps = int(len(train_dataloader) * EPOCHS * 0.1) 
    print(f"Starting training for {EPOCHS} epochs...")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Total steps per epoch: {len(train_dataloader)}")
    print(f"Warmup steps: {warmup_steps}")

    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        epochs=EPOCHS,
        warmup_steps=warmup_steps,
        optimizer_params={'lr': LEARNING_RATE},
        weight_decay=0.01,
        show_progress_bar=True,
        output_path=HUB_MODEL_NAME.split('/')[-1]
    )
    
    print("Training complete.")

    # --- 5. Push to Hub ---
    print(f"Pushing model to Hub at '{HUB_MODEL_NAME}'...")
    
    try:
        api = HfApi()
        api.create_repo(repo_id=HUB_MODEL_NAME, repo_type="model", exist_ok=True, private=True)
        
        model.push_to_hub(
            repo_id=HUB_MODEL_NAME,
            commit_message="End of training script.",
            private=True,
            exist_ok=True,
        )
        print(f"Successfully pushed model to {HUB_MODEL_NAME}")
    except Exception as e:
        print(f"Error pushing to hub: {e}")
        print("You can manually push the model from the saved directory:")
        print(f"`sentence-transformers-cli upload_model {HUB_MODEL_NAME.split('/')[-1]} {HUB_MODEL_NAME}`")

if __name__ == "__main__":
    main()
