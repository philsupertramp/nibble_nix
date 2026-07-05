import json
import base64
from io import BytesIO
import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm
from typing import List

# --- Configuration ---
MODEL_ID = "microsoft/Florence-2-base" # You can also use "microsoft/Florence-2-base"
DATASET_ID = "wulipc/CC-OCR" # SROIE dataset
DATASET_SPLIT = "test" # Use "train" for training, "test" for validation
OUTPUT_FILE = "ocr_correction_dataset.jsonl"
BATCH_SIZE = 8  # <-- TUNE THIS based on your GPU memory (e.g., 4, 8, 16)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")
print(f"Using batch size: {BATCH_SIZE}")

# --- Load Model and Processor ---
print(f"Loading model: {MODEL_ID}")
# trust_remote_code=True is required for Florence 2
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, trust_remote_code=True).to(DEVICE)
processor = AutoProcessor.from_pretrained(MODEL_ID, trust_remote_code=True)

# --- Load Dataset ---
print(f"Loading dataset: {DATASET_ID}")
# streaming=False is correct for batching, as we need to iterate freely
dataset = load_dataset(DATASET_ID, 'doc_parsing', split=DATASET_SPLIT, streaming=False) 
print(f"Dataset loaded. Total examples: {dataset.num_rows}")

def run_florence_ocr_batch(images: List[Image.Image]) -> List[str]:
    """Runs Florence-2 OCR on a batch of PIL images and returns a list of texts."""
    if not images:
        return []

    task_prompt = "<OCR>"
    prompts = [task_prompt] * len(images)
    # Get original image sizes for post-processing
    image_sizes = [image.size for image in images] # List of (width, height) tuples

    # Process the batch of images and prompts
    # padding=True is crucial for batching
    inputs = processor(text=prompts, images=images, return_tensors="pt", padding=True).to(DEVICE)
    
    with torch.no_grad():
        generated_ids = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            num_beams=3,
        )
    
    # Decode the entire batch
    generated_texts = processor.batch_decode(generated_ids, skip_special_tokens=False)
    
    # Post-process each item in the batch individually
    parsed_texts = []
    for gen_text, img_size in zip(generated_texts, image_sizes):
        try:
            # Pass the original (width, height) for correct parsing
            parsed_output = processor.post_process_generation(
                gen_text, 
                task="<OCR>", 
                image_size=img_size 
            )
            # Get the text from the parsed dict
            parsed_texts.append(parsed_output.get("<OCR>", ""))
        except Exception as e:
            print(f"Warning: Could not parse output: {gen_text}. Error: {e}")
            parsed_texts.append("") # Append empty string on parsing failure
            
    return parsed_texts

def get_ground_truth_text(example: dict) -> str:
    """Extracts and cleans the ground truth text from an SROIE example."""
    # SROIE stores ground truth in a 'text' field, which is a list of strings
    if 'answer' in example:
        if isinstance(example['answer'], list):
            return " ".join(example['answer']).replace("\n", " ").strip()
        return example['answer'].replace('\n', ' ').strip()
    # Handle other possible formats if necessary
    elif 'ground_truth' in example:
        # This is common in other datasets
        gt_data = json.loads(example['ground_truth'])
        return gt_data.get('gt_parse', {}).get('text', '')
    return ""

def process_and_write_batch(batch_images, batch_examples, file_handle):
    """Helper function to process a batch and write results to the file."""
    if not batch_images:
        return 0
        
    # 1. Get "noisy" text from Florence 2 for the whole batch
    noisy_texts = run_florence_ocr_batch(batch_images)
    
    written_count = 0
    # 2. Iterate through batch results, get "clean" text, and write
    for noisy_text, example in zip(noisy_texts, batch_examples):
        clean_text = get_ground_truth_text(example)
        
        # 3. Save if both are valid
        if noisy_text and clean_text:
            file_handle.write(json.dumps({'noisy': noisy_text, 'clean': clean_text}) + '\n')
            written_count += 1
            
    return written_count

# --- Main Processing Loop ---
print(f"Starting processing... Output will be saved to {OUTPUT_FILE}")
count = 0
batch_images = []
batch_examples = []

with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    # Use tqdm for a progress bar
    for example in tqdm(dataset, total=dataset.num_rows):
        try:
            # 1. Decode image and convert to RGB
            image_bytes = base64.b64decode(example['image'])
            image = Image.open(BytesIO(image_bytes))
            if image.mode != "RGB":
                image = image.convert("RGB")
            
            # 2. Add to batch
            batch_images.append(image)
            batch_examples.append(example)

            # 3. Process batch when full
            if len(batch_images) == BATCH_SIZE:
                count += process_and_write_batch(batch_images, batch_examples, f)
                
                # Clear the batch
                batch_images = []
                batch_examples = []
                
        except Exception as e:
            print(f"Error processing example (pre-batching): {e}")
            # Optionally skip this example, or clear batch if needed
            # For simplicity, we just print and continue
            
    # --- Process any remaining examples ---
    if batch_images:
        print(f"Processing final batch of {len(batch_images)} examples...")
        count += process_and_write_batch(batch_images, batch_examples, f)

print(f"Processing complete. Saved {count} valid (noisy, clean) pairs to {OUTPUT_FILE}.")
