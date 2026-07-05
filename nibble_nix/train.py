#!/usr/bin/env python3
"""
Hybrid OCR Training (Scaled & Streamed)
- Loads a pre-generated (noisy, clean) dataset from a .jsonl file *by streaming*.
- Builds character vocabulary from the data *while scanning*.
- Splits data indices (offsets) into training and validation sets.
- Character-level alignment (handles rn->m etc.)
- Char-level Transformer encoder training (manual loop) with streaming dataset.
- Token-level T5-small / Flan-T5-small fine-tuning with LoRA (Hugging Face Trainer)
  using a streaming dataset that performs char-correction on-the-fly.
"""

import difflib
import random
import re
import os
import json
from typing import List, Tuple, Dict, Any
from tqdm import tqdm
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Trainer,
    TrainingArguments,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, PeftModel

# Set environment variable for T5 model if not already set
os.environ.setdefault('T5_MODEL', 't5-small')

# ----------------------------
# Alignment helper (Unchanged)
# ----------------------------

def align_noisy_to_clean(noisy: str, clean: str, delete_token: str = "<DEL>") -> Tuple[List[str], Dict[int, str]]:
    """
    Align noisy -> clean so the returned `aligned_targets` has length == len(noisy).
    [... original function code ...]
    """
    sm = difflib.SequenceMatcher(a=noisy, b=clean)
    aligned_targets: List[str] = []
    inserts_after: Dict[int, str] = {}

    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                aligned_targets.append(clean[j1 + k])
        elif tag == "replace":
            len_a = i2 - i1
            len_b = j2 - j1
            if len_a == len_b:
                for k in range(len_a):
                    aligned_targets.append(clean[j1 + k])
            elif len_a > len_b:
                # noisy longer -> assign available clean chars, mark rest as DELETE
                for k in range(len_b):
                    aligned_targets.append(clean[j1 + k])
                for _ in range(len_a - len_b):
                    aligned_targets.append(delete_token)
            else:
                # clean longer -> assign first clean char to first noisy char, record remaining as inserts
                aligned_targets.append(clean[j1])
                remaining = clean[j1 + 1:j2]
                if remaining:
                    inserts_after[len(aligned_targets) - 1] = "".join(remaining)
        elif tag == "delete":
            for _ in range(i2 - i1):
                aligned_targets.append(delete_token)
        elif tag == "insert":
            ins_text = clean[j1:j2]
            if len(aligned_targets) == 0:
                # attach to position 0 for now
                inserts_after.setdefault(0, "")
                inserts_after[0] += ins_text
            else:
                pos = len(aligned_targets) - 1
                inserts_after.setdefault(pos, "")
                inserts_after[pos] += ins_text
        else:
            raise RuntimeError(f"Unknown opcode tag: {tag}")

    # Safety pad/truncate
    if len(aligned_targets) != len(noisy):
        if len(aligned_targets) < len(noisy):
            aligned_targets += [delete_token] * (len(noisy) - len(aligned_targets))
        else:
            aligned_targets = aligned_targets[: len(noisy)]

    return aligned_targets, inserts_after


# ----------------------------
# NEW: Streaming Char dataset (aligned) (Unchanged from previous)
# ----------------------------
class StreamingCharOCRDataset(Dataset):
    """
    PyTorch Dataset that reads from a .jsonl file line by line using offsets.
    This avoids loading the entire dataset into RAM.
    """

    def __init__(self, jsonl_path: str, line_offsets: List[int], char2id: Dict[str, int], delete_token: str = "<DEL>"):
        self.jsonl_path = jsonl_path
        self.line_offsets = line_offsets
        self.char2id = dict(char2id)  # copy
        self.id2char = {v: k for k, v in self.char2id.items()}
        self.delete_token = delete_token

        if delete_token not in self.char2id:
            new_id = max(self.char2id.values()) + 1
            self.char2id[delete_token] = new_id
            self.id2char[new_id] = delete_token

        # Set pad and unk ids (required in collate)
        if '<pad>' not in self.char2id:
            self.char2id['<pad>'] = 0
            self.id2char[0] = '<pad>'
        if '<unk>' not in self.char2id:
            new_id = max(self.char2id.values()) + 1
            self.char2id['<unk>'] = new_id
            self.id2char[new_id] = '<unk>'

    def __len__(self) -> int:
        return len(self.line_offsets)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        offset = self.line_offsets[idx]
        
        # Open/seek/read the specific line
        try:
            with open(self.jsonl_path, 'r', encoding='utf-8') as f:
                f.seek(offset)
                line = f.readline()
                data = json.loads(line)
        except Exception as e:
            print(f"Error reading line at offset {offset} for index {idx}: {e}")
            # Return a dummy item that collate_fn will skip
            return {
                'input_ids': torch.tensor([], dtype=torch.long),
                'labels': torch.tensor([], dtype=torch.long),
                'noisy': "", 'clean': "", 'inserts_after': {},
            }

        noisy = data['noisy']
        clean = data['clean']
        
        # Handle empty noisy string case, which can happen with real OCR
        if not noisy:
            # Return empty/dummy tensors
            return {
                'input_ids': torch.tensor([], dtype=torch.long),
                'labels': torch.tensor([], dtype=torch.long),
                'noisy': noisy,
                'clean': clean,
                'inserts_after': {},
            }

        aligned_targets, inserts_after = align_noisy_to_clean(noisy, clean, delete_token=self.delete_token)

        x_ids = torch.tensor([self.char2id.get(c, self.char2id['<unk>']) for c in noisy], dtype=torch.long)
        y_ids = torch.tensor([self.char2id.get(t, self.char2id['<unk>']) for t in aligned_targets], dtype=torch.long)

        return {
            'input_ids': x_ids,
            'labels': y_ids,
            'noisy': noisy,
            'clean': clean,
            'inserts_after': inserts_after,
        }


# ----------------------------
# Collate function for char dataset (Unchanged)
# ----------------------------

def collate_fn_aligned(batch: List[Dict[str, Any]], pad_id: int = 0, ignore_index: int = -100):
    # Filter out empty items
    valid_batch = [item for item in batch if item['input_ids'].numel() > 0]
    
    # If all items in batch were empty, return None
    if not valid_batch:
        return None, None, None

    xs = [item['input_ids'] for item in valid_batch]
    ys = [item['labels'] for item in valid_batch]
    metas = [{'noisy': item['noisy'], 'clean': item['clean'], 'inserts_after': item['inserts_after']} for item in valid_batch]

    max_len = max(x.size(0) for x in xs)
    xs_pad = []
    ys_pad = []

    for x, y in zip(xs, ys):
        L = x.size(0)
        if L < max_len:
            pad_len = max_len - L
            x_padded = torch.cat([x, torch.full((pad_len,), pad_id, dtype=torch.long)])
            y_padded = torch.cat([y, torch.full((pad_len,), ignore_index, dtype=torch.long)])
        else:
            x_padded = x
            y_padded = y
        xs_pad.append(x_padded)
        ys_pad.append(y_padded)

    xb = torch.stack(xs_pad, dim=0)
    yb = torch.stack(ys_pad, dim=0)
    return xb, yb, metas


# ----------------------------
# Char model: small Transformer encoder (Unchanged)
# ----------------------------
class CharOCRModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, nhead: int = 4, nlayers: int = 2):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, batch_first=True) # Set batch_first=True
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        # x: (B, L)
        emb = self.embed(x)  # (B, L, D)
        # TransformerEncoder expects (B, L, D) because batch_first=True
        out = self.encoder(emb) # (B, L, D)
        logits = self.fc(out)  # (B, L, V)
        return logits


# ----------------------------
# NEW: Streaming Token-level dataset class (Unchanged from previous)
# ----------------------------
class StreamingTokenSeq2SeqDataset(Dataset):
    """
    Reads from the .jsonl file, runs the char_model inference on-the-fly,
    and tokenizes the result for the T5 model.
    """
    def __init__(self, 
                 jsonl_path: str, 
                 line_offsets: List[int], 
                 tokenizer, 
                 char_model: CharOCRModel,
                 char2id: Dict[str, int],
                 id2char: Dict[str, int],
                 device: torch.device,
                 max_length: int = 128):
        
        self.jsonl_path = jsonl_path
        self.line_offsets = line_offsets
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Char model components
        self.char_model = char_model
        self.char2id = char2id
        self.id2char = id2char
        self.device = device
        
        # Ensure char model is in eval mode
        self.char_model.eval()

    def __len__(self) -> int:
        return len(self.line_offsets)

    def _run_single_char_inference(self, text: str) -> str:
        """Helper to run char model on a single string."""
        if not text:
            return " " # Use a space to avoid tokenizer errors
            
        try:
            x_ids = torch.tensor([[self.char2id.get(c, self.char2id['<unk>']) for c in text]], dtype=torch.long).to(self.device)
            
            with torch.no_grad():
                logits = self.char_model(x_ids) # (1, L, V)
                
            preds = logits.argmax(dim=-1)[0].cpu().tolist()
            pred_text = ''.join([self.id2char.get(i, '') for i in preds])
            
            # Post-process: remove <DEL> tokens and collapse spaces
            pred_text = pred_text.replace("<DEL>", "")
            pred_text = re.sub(r'\s+', ' ', pred_text).strip()
            
            # Handle case where correction results in empty string
            if not pred_text:
                return " "
            
            return pred_text
            
        except Exception as e:
            print(f"Error during single char inference for text '{text}': {e}")
            return " " # Return space on error


    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        offset = self.line_offsets[idx]
        
        # Open/seek/read the specific line
        try:
            with open(self.jsonl_path, 'r', encoding='utf-8') as f:
                f.seek(offset)
                line = f.readline()
                data = json.loads(line)
        except Exception as e:
            print(f"Error reading line at offset {offset} for index {idx}: {e}")
            # Return a dummy item
            data = {'noisy': 'error', 'clean': 'error'}
            
        noisy = data['noisy']
        clean = data['clean']
        
        # 1. Run char-level correction on-the-fly
        inp = self._run_single_char_inference(noisy)
        tgt = clean

        # 2. Tokenize for Seq2Seq
        enc = self.tokenizer(inp, truncation=True, padding='max_length', max_length=self.max_length, return_tensors='pt')
        lab = self.tokenizer(tgt, truncation=True, padding='max_length', max_length=self.max_length, return_tensors='pt')
        
        input_ids = enc['input_ids'].squeeze(0)
        attention_mask = enc['attention_mask'].squeeze(0)
        labels = lab['input_ids'].squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100
        
        return {'input_ids': input_ids, 'attention_mask': attention_mask, 'labels': labels}


# ----------------------------
# Small utility: compute CER / WER (Unchanged)
# ----------------------------

def calc_cer(ref: str, hyp: str) -> float:
    # simple Levenshtein at char level
    import numpy as np
    r = list(ref) # Use list of chars
    h = list(hyp) # Use list of chars
    
    if not r:
        return 1.0 if h else 0.0
    if not h:
        return 1.0 if r else 0.0

    d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        d[i][0] = i
    for j in range(len(h) + 1):
        d[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    return d[len(r)][len(h)] / max(1, len(r))


def calc_wer(ref: str, hyp: str) -> float:
    # word-level Levenshtein
    r = ref.split()
    h = hyp.split()

    if not r:
        return 1.0 if h else 0.0
    if not h:
        return 1.0 if r else 0.0

    d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        d[i][0] = i
    for j in range(len(h) + 1):
        d[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    return d[len(r)][len(h)] / max(1, len(r))

# ----------------------------
# Helper function to run char model inference (Unchanged)
# ----------------------------

def run_char_model_inference(model: CharOCRModel, noisy_texts: List[str], char2id: Dict[str, int], id2char: Dict[str, int], device: torch.device) -> List[str]:
    """Runs the character model on a list of noisy texts and returns corrected texts."""
    model.eval()
    corrected_texts = []
    with torch.no_grad():
        for text in noisy_texts:
            if not text:
                corrected_texts.append("")
                continue
                
            x_ids = torch.tensor([[char2id.get(c, char2id['<unk>']) for c in text]], dtype=torch.long).to(device)
            logits = model(x_ids)
            preds = logits.argmax(dim=-1)[0].cpu().tolist()
            pred_text = ''.join([id2char.get(i, '') for i in preds])
            # Post-process: remove <DEL> tokens and optional: collapse spaces
            pred_text = pred_text.replace("<DEL>", "")
            pred_text = re.sub(r'\s+', ' ', pred_text).strip()
            corrected_texts.append(pred_text)
    return corrected_texts

# ----------------------------
# Main training function (MODIFIED)
# ----------------------------

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)

    # --- 1. Scan Data File, Build Vocab, and Get Line Offsets ---
    DATA_FILE = "ocr_correction_dataset.jsonl"
    print(f"Scanning data from {DATA_FILE} to build vocab and index...")
    
    line_offsets = []
    all_chars = set()
    
    try:
        with open(DATA_FILE, 'r', encoding='utf-8') as f:
            while True:
                offset = f.tell() # Get byte offset *before* reading line
                line = f.readline()
                if not line:
                    break # End of file
                    
                line_offsets.append(offset)
                
                try:
                    data = json.loads(line)
                    # Build vocab from both clean and noisy
                    all_chars.update(list(data['noisy']))
                    all_chars.update(list(data['clean']))
                except json.JSONDecodeError:
                    print(f"Warning: Skipping malformed JSON line at offset {offset}")
                    line_offsets.pop() # Remove offset if line was bad

    except FileNotFoundError:
        print(f"Error: Data file not found: {DATA_FILE}")
        print("Please run prepare_data.py first to generate the dataset.")
        return
        
    if not line_offsets:
        print("Error: No data loaded. Exiting.")
        return

    print(f"Scanned {len(line_offsets)} total examples.")

    # --- 2. Create Train/Val Split (of indices/offsets) ---
    # We split the indices, not the data itself
    indices = list(range(len(line_offsets)))
    
    # *** FIX 1: Add check for very small datasets ***
    if len(indices) < 2:
        print(f"Warning: Dataset is too small ({len(indices)} samples). Need at least 2 samples for a train/val split.")
        print("Using all data for both training and validation. Model will overfit.")
        train_indices = indices
        val_indices = indices
        if not indices:
             print("Error: No data found at all.")
             return
    elif len(indices) < 10: # Handle cases > 1 but still too small for 10% split
        print(f"Warning: Dataset is small ({len(indices)} samples). Using 1 sample for validation.")
        train_indices, val_indices = train_test_split(indices, test_size=1, random_state=42)
    else:
        train_indices, val_indices = train_test_split(indices, test_size=0.1, random_state=42)

    train_offsets = [line_offsets[i] for i in train_indices]
    val_offsets = [line_offsets[i] for i in val_indices]
    
    print(f"Training examples: {len(train_offsets)}, Validation examples: {len(val_offsets)}")
    
    # Clear large intermediate lists
    del line_offsets, indices, train_indices, val_indices

    # --- 3. Build Char Vocab (from the scanned chars) ---
    print("Building character vocabulary...")
    char_list = sorted(list(all_chars))
    char2id = {c: i + 1 for i, c in enumerate(char_list)}
    char2id['<pad>'] = 0
    char2id['<unk>'] = max(char2id.values()) + 1
    # <DEL> will be added by dataset
    print(f"Vocabulary size (pre-special tokens): {len(char_list)}")
    del all_chars # Free memory


    # --- 4. Char-level Model Training ---
    
    # Create *streaming* datasets
    # We instantiate a dummy dataset just to get the final vocab
    # (which adds <DEL>)
    # Use train_offsets[0:1] to handle case where train_offsets might be empty
    first_offset = train_offsets[0:1]
    if not first_offset:
        print("Error: No training data available after split. Exiting.")
        return
        
    dummy_ds_for_vocab = StreamingCharOCRDataset(DATA_FILE, first_offset, char2id)
    char2id = dummy_ds_for_vocab.char2id
    id2char = dummy_ds_for_vocab.id2char
    vocab_size = max(char2id.values()) + 1
    print(f"Final vocab size (with special tokens): {vocab_size}")
    del dummy_ds_for_vocab

    char_ds_train = StreamingCharOCRDataset(DATA_FILE, train_offsets, char2id)
    char_ds_val = StreamingCharOCRDataset(DATA_FILE, val_offsets, char2id) # Use train vocab

    char_loader_train = DataLoader(
        char_ds_train,
        batch_size=2,
        shuffle=True,
        collate_fn=lambda b: collate_fn_aligned(b, pad_id=char2id['<pad>'], ignore_index=-100),
        num_workers=0
    ) # num_workers=0 is safer for file seeking
    char_loader_val = DataLoader(
        char_ds_val,
        batch_size=4,
        shuffle=False,
        collate_fn=lambda b: collate_fn_aligned(b, pad_id=char2id['<pad>'], ignore_index=-100),
        num_workers=0
    )

    # Instantiate char model
    char_model = CharOCRModel(vocab_size=vocab_size, d_model=256, nhead=8, nlayers=4).to(device)
    char_optimizer = optim.Adam(char_model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    
    n_char_epochs = 10 
    best_val_loss = float('inf')
    CHAR_MODEL_PATH = "char_model_best.pth"

    print('Training char-level model...')
    for epoch in range(n_char_epochs):
        char_model.train()
        total_loss = 0.0
        for xb, yb, metas in tqdm(char_loader_train, desc=f"Epoch {epoch+1}/{n_char_epochs} [Train]"):
            if xb is None: continue # Skip empty batches
            xb = xb.to(device)
            yb = yb.to(device)
            
            logits = char_model(xb)  # (B, L, V)
            B, L, V = logits.shape
            loss = criterion(logits.view(-1, V), yb.view(-1))
            
            char_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(char_model.parameters(), 1.0) # Add gradient clipping
            char_optimizer.step()
            total_loss += loss.item()
        
        avg_train_loss = total_loss / max(1, len(char_loader_train))

        # Validation loop
        char_model.eval()
        total_val_loss = 0.0
        with torch.no_grad():
            for xb, yb, metas in tqdm(char_loader_val, desc=f"Epoch {epoch+1}/{n_char_epochs} [Val]"):
                if xb is None: continue
                xb = xb.to(device)
                yb = yb.to(device)
                logits = char_model(xb)
                B, L, V = logits.shape
                loss = criterion(logits.view(-1, V), yb.view(-1))
                total_val_loss += loss.item()

        avg_val_loss = total_val_loss / max(1, len(char_loader_val))
        print(f'Epoch {epoch+1}/{n_char_epochs} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}')

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(char_model.state_dict(), CHAR_MODEL_PATH)
            print(f"New best model saved to {CHAR_MODEL_PATH}")

    # Load best char model for next stage
    print(f"Loading best char model from {CHAR_MODEL_PATH}")
    char_model.load_state_dict(torch.load(CHAR_MODEL_PATH))
    char_model.eval() # Set to eval mode for inference in the dataset


    # --- 5. Token-level (T5-small) fine-tuning ---
    MODEL_NAME = os.environ.get('T5_MODEL', 't5-small')
    print(f'Loading tokenizer and model: {MODEL_NAME}')
    token_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    token_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

    # Apply LoRA adapters
    lora_config = LoraConfig(r=8, lora_alpha=16, target_modules=["q", "v"], lora_dropout=0.05, bias="none", task_type="SEQ_2_SEQ_LM")
    token_model = get_peft_model(token_model, lora_config)
    print("T5 model with LoRA adapters:")
    token_model.print_trainable_parameters()

    # Create *streaming* token-level datasets
    # These will run char-correction on-the-fly
    print("Creating streaming token-level datasets...")
    token_train_ds = StreamingTokenSeq2SeqDataset(
        DATA_FILE, train_offsets, token_tokenizer, 
        char_model, char2id, id2char, device, 
        max_length=256
    )
    token_val_ds = StreamingTokenSeq2SeqDataset(
        DATA_FILE, val_offsets, token_tokenizer, 
        char_model, char2id, id2char, device, 
        max_length=256
    )
    
    # We no longer need the offset lists in main
    del train_offsets, val_offsets

    data_collator = DataCollatorForSeq2Seq(token_tokenizer, model=token_model)

    training_args = TrainingArguments(
        output_dir='./t5_ocr_train',
        per_device_train_batch_size=2,
        per_device_eval_batch_size=1,
        num_train_epochs=5, 
        logging_steps=50,
        save_strategy="epoch",
        evaluation_strategy="epoch",
        learning_rate=3e-4, 
        fp16=torch.cuda.is_available(), 
        remove_unused_columns=False,
        load_best_model_at_end=True,
        # Set num_workers=0 to avoid CUDA errors in subprocesses
        # when using the char_model on-the-fly
        dataloader_num_workers=0, 
    )

    trainer = Trainer(
        model=token_model,
        args=training_args,
        train_dataset=token_train_ds,
        eval_dataset=token_val_ds,
        tokenizer=token_tokenizer,
        data_collator=data_collator,
    )

    print('Starting token-level fine-tuning (LoRA)...')
    trainer.train()
    
    # Save the final LoRA adapters
    TOKEN_MODEL_PATH = "./t5_lora_final"
    trainer.save_model(TOKEN_MODEL_PATH)
    print(f"Final token model (LoRA) saved to {TOKEN_MODEL_PATH}")
    
    # Clean up models from VRAM (optional, but good practice)
    del token_model, trainer
    torch.cuda.empty_cache()


    # --- 6. Final Hybrid Inference Examples ---
    print('\n--- Hybrid inference examples (from validation set) ---')
    
    # Load the base T5 and apply the saved adapters
    base_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    token_model_final = PeftModel.from_pretrained(base_model, TOKEN_MODEL_PATH).to(device)
    token_model_final.eval()
    
    # *** FIX 2: Get offsets directly from the validation dataset object ***
    # We no longer need to re-split, just get the offsets from the token_val_ds
    val_offsets_final = token_val_ds.line_offsets[:10] # Get first 10
    
    print(f"Fetching {len(val_offsets_final)} validation examples for inference...")
    
    if not val_offsets_final:
        print("No validation examples to show.")
        return

    example_data = []
    with open(DATA_FILE, 'r', encoding='utf-8') as f:
        for offset in val_offsets_final:
            f.seek(offset)
            line = f.readline()
            data = json.loads(line)
            example_data.append((data['noisy'], data['clean']))

    for i, (noisy, clean) in enumerate(example_data):
        
        # 1. Run Char-level correction
        # We use the helper function here
        char_corrected = run_char_model_inference(char_model, [noisy], char2id, id2char, device)[0]

        # 2. Token model inference
        inputs = token_tokenizer(char_corrected, return_tensors='pt')
        with torch.no_grad():
            outputs = token_model_final.generate(**{k: v.to(device) for k, v in inputs.items()}, max_new_tokens=256)
        final = token_tokenizer.decode(outputs[0], skip_special_tokens=True)

        print(f'EXAMPLE {i+1}')
        print('NOISY (Input)       :', noisy)
        print('CHAR-CORRECTED      :', char_corrected)
        print('FINAL (T5)          :', final)
        print('CLEAN (Ground Truth):', clean)
        print(f'CER (Noisy vs Clean)  : {calc_cer(clean, noisy):.4f}')
        print(f'CER (Final vs Clean)  : {calc_cer(clean, final):.4f}')
        print(f'WER (Final vs Clean)  : {calc_wer(clean, final):.4f}')
        print('---')


if __name__ == '__main__':
    main()
