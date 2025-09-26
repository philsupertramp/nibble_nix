import json
from datasets import load_dataset, Dataset, DatasetDict
from transformers import T5Config, T5ForConditionalGeneration, T5Tokenizer, Seq2SeqTrainingArguments, Seq2SeqTrainer, DataCollatorForSeq2Seq
import sentencepiece as spm
from tqdm import tqdm
import os

# paths
SPM_MODEL = "spm_de.model"
SPM_VOCAB = "spm_de.vocab"
DATA_FILE = "german_pairs.jsonl"
CONVERTED_DS_FILE = 'german_train.jsonl'
batch_size = 4

# load tokenizer based on trained sentencepiece
tokenizer = T5Tokenizer(SPM_MODEL, model_max_length=128)  # tokenizer_file works if supported
# if tokenizer lacks pad token, add it:
if tokenizer.pad_token is None:
    tokenizer.add_special_tokens({"pad_token": "<pad>"})

# create dataset from jsonl

def gen_records():
    out_file = open(CONVERTED_DS_FILE, 'w')
    with open(DATA_FILE, encoding="utf-8") as f:
        for line in tqdm(f, total=100_108):
            j = json.loads(line)
            out_file.write(json.dumps({"id": j["id"], "input_text": j["noisy"], "target_text": j["clean"]}))
            out_file.write('\n')

if not os.path.exists(CONVERTED_DS_FILE):
    gen_records()

ds = load_dataset('json', data_files=CONVERTED_DS_FILE)['train']
# small split
ds = ds.train_test_split(test_size=0.1, seed=42)
train_ds = ds["train"]
eval_ds = ds["test"]

max_len = 128
def preprocess(batch):
    model_inputs = tokenizer(batch["input_text"], truncation=True, padding="max_length", max_length=max_len)
    labels = tokenizer(batch["target_text"], truncation=True, padding="max_length", max_length=max_len)
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs

train_ds = train_ds.map(
    preprocess,
    num_proc=8,
    batched=True,
    remove_columns=train_ds.column_names
)
eval_ds = eval_ds.map(
    preprocess,
    batched=True,
    num_proc=8,
    remove_columns=eval_ds.column_names
)

DatasetDict({'train': train_ds, 'valid': eval_ds}).push_to_hub('NibbleNix-DE')

pad_id = tokenizer.pad_token_id
print("pad_token:", tokenizer.pad_token, "pad_id:", pad_id)

# tiny T5 config — make sure to set pad_token_id and decoder_start_token_id
config = T5Config(
    vocab_size=tokenizer.vocab_size,   # use actual tokenizer size
    d_model=256,
    d_ff=1024,
    num_layers=4,
    num_decoder_layers=4,
    num_heads=4,
    dropout_rate=0.1,
    pad_token_id=pad_id,
    decoder_start_token_id=pad_id
)

model = T5ForConditionalGeneration(config)

# because we called tokenizer.add_special_tokens earlier, resize embeddings:
model.resize_token_embeddings(len(tokenizer))

# training args
training_args = Seq2SeqTrainingArguments(
    output_dir="./tiny_t5_de",
    per_device_train_batch_size=batch_size * 32,
    per_device_eval_batch_size=batch_size * 32,
    predict_with_generate=True,
    logging_steps=100,
    save_steps=2000,
    eval_steps=-0.25,
    num_train_epochs=3,
    learning_rate=5e-4,
    fp16=False,       # set True if you have fp16 support
    push_to_hub=True,
    save_total_limit=2,
    eval_strategy="steps",
    torch_empty_cache_steps=2000,
    load_best_model_at_end=True,
    report_to='wandb',
    hub_model_id='philipp-zettl/NibbleNix-T5'
)

data_collator = DataCollatorForSeq2Seq(tokenizer, model=model)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

trainer.train()
trainer.save_model("./tiny_t5_de/final")
trainer.push_to_hub('philipp-zettl/NibbleNix-T5')

