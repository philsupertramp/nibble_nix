#!/usr/bin/env python3
"""
Hybrid OCR Post-Processor POC
- Char-level correction model (sequence tagging)
- Token-level T5-small / Flan-T5-small with LoRA adapters
- Synthetic OCR noise generator
- Hybrid inference pipeline
"""

import random
import re
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

# ----------------------------
# 1️⃣ Synthetic OCR noise generator
# ----------------------------
def add_ocr_noise(text, p_sub=0.05, p_delete=0.01, p_space=0.01):
    subs = {'I':'1','l':'1','0':'O','O':'0','f':'r','rn':'m'}
    umlauts = {'ä':'a','ö':'o','ü':'u','Ä':'A','Ö':'O','Ü':'U'}

    for orig, repl in subs.items():
        text = re.sub(orig, lambda m: repl if random.random() < p_sub else m.group(0), text)
    for orig, repl in umlauts.items():
        text = re.sub(orig, lambda m: repl if random.random() < p_sub else m.group(0), text)
    text = ''.join([c for c in text if random.random() > p_delete])
    words = text.split()
    for i in range(len(words)-1):
        if random.random() < p_space:
            words[i] += ' '
    return ' '.join(words)

# ----------------------------
# 2️⃣ Character-level dataset & model
# ----------------------------
class CharOCRDataset(Dataset):
    def __init__(self, noisy_texts, clean_texts, char2id):
        self.noisy_texts = noisy_texts
        self.clean_texts = clean_texts
        self.char2id = char2id
        self.id2char = {v:k for k,v in char2id.items()}

    def __len__(self):
        return len(self.noisy_texts)

    def __getitem__(self, idx):
        x = torch.tensor([self.char2id.get(c, self.char2id['<unk>']) for c in self.noisy_texts[idx]], dtype=torch.long)
        y = torch.tensor([self.char2id.get(c, self.char2id['<unk>']) for c in self.clean_texts[idx]], dtype=torch.long)
        return x, y

class CharOCRModel(nn.Module):
    def __init__(self, vocab_size, d_model=128):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=4)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        x = self.embed(x)
        x = self.encoder(x)
        return self.fc(x)  # logits over vocab per char

# ----------------------------
# 3️⃣ Token-level T5-small with LoRA
# ----------------------------
MODEL_NAME = "t5-small"  # or "flan-t5-small"
token_tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
token_model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

# LoRA adapters
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q","v"],
    lora_dropout=0.05,
    bias="none",
    task_type="SEQ_2_SEQ_LM"
)
token_model = get_peft_model(token_model, lora_config)

# ----------------------------
# 4️⃣ Hybrid inference pipeline
# ----------------------------
def hybrid_ocr_postprocess(page_text, char_model, token_model, char2id, token_tokenizer):
    id2char = {v:k for k,v in char2id.items()}

    # 4a. Char-level model
    char_ids = torch.tensor([[char2id.get(c, char2id['<unk>']) for c in page_text]], dtype=torch.long)
    char_logits = char_model(char_ids)
    char_preds = char_logits.argmax(dim=-1)[0]
    char_corrected = ''.join([id2char[idx.item()] for idx in char_preds])

    # 4b. Token-level T5 model
    inputs = token_tokenizer(char_corrected, return_tensors='pt')
    outputs = token_model.generate(**inputs)
    corrected_text = token_tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Log for debugging
    print("----- DEBUG LOG -----")
    print("Original text: ", page_text)
    print("Char-corrected: ", char_corrected)
    print("Token-corrected: ", corrected_text)
    print("---------------------\n")

    return corrected_text

# ----------------------------
# 5️⃣ POC example usage
# ----------------------------
if __name__ == "__main__":
    # Build char vocab
    all_chars = list("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZäöüÄÖÜ0123456789 .,;:-!?()")
    char2id = {c:i+1 for i,c in enumerate(all_chars)}
    char2id['<pad>'] = 0
    char2id['<unk>'] = len(char2id)

    # Sample text
    clean_page = "Die Versicherungspolice ist gültig ab dem 01.01.2025."
    noisy_page = add_ocr_noise(clean_page)
    print("Noisy input:", noisy_page, "\n")

    # Char-level model POC
    char_model = CharOCRModel(vocab_size=len(char2id))
    # Normally you'd train here; for POC we use random weights

    # Hybrid postprocess
    corrected_page = hybrid_ocr_postprocess(noisy_page, char_model, token_model, char2id, token_tokenizer)
    print("Final corrected page:\n", corrected_page)
