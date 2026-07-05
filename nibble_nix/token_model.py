from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

model_name = "t5-small"  # or "flan-t5-small"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

# LoRA config for language/domain adaptation
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q", "v"],  # attention weights
    lora_dropout=0.05,
    bias="none",
    task_type="SEQ_2_SEQ_LM"
)
model = get_peft_model(model, lora_config)

# Example dataset formatting
def preprocess(tokenizer, noisy_texts, clean_texts, max_length=512):
    inputs = tokenizer(noisy_texts, padding='max_length', truncation=True, max_length=max_length, return_tensors='pt')
    labels = tokenizer(clean_texts, padding='max_length', truncation=True, max_length=max_length, return_tensors='pt')
    labels = labels.input_ids.clone()
    labels[labels == tokenizer.pad_token_id] = -100  # ignore padding in loss
    return {'input_ids': inputs.input_ids, 'attention_mask': inputs.attention_mask, 'labels': labels}

# Training arguments
training_args = TrainingArguments(
    output_dir="./t5_ocr_poc",
    num_train_epochs=2,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    save_total_limit=2,
    evaluation_strategy="steps",
    eval_steps=500,
    logging_steps=100,
    learning_rate=3e-4,
    save_strategy="steps",
    save_steps=500,
    fp16=False,
)

# Trainer
# dataset = preprocess(tokenizer, noisy_texts, clean_texts)
# trainer = Trainer(model=model, args=training_args, train_dataset=dataset, eval_dataset=dataset)
# trainer.train()

