from transformers import T5ForConditionalGeneration, T5TokenizerFast
from jiwer import wer, cer
import json

model_dir = "./tiny_t5_de/final"
tokenizer = T5TokenizerFast.from_pretrained(model_dir)
model = T5ForConditionalGeneration.from_pretrained(model_dir)

# load test pairs (use the same split or holdout)
with open("german_pairs.jsonl", encoding="utf-8") as f:
    data = [json.loads(l) for l in f]

# keep last 10 as demo eval
items = data[-50:]

hyps = []
refs = []
for it in items:
    noisy = it["noisy"]
    input_ids = tokenizer(noisy, return_tensors="pt", truncation=True, padding=True).input_ids
    out = model.generate(input_ids, max_length=128, num_beams=4)
    pred = tokenizer.decode(out[0], skip_special_tokens=True)
    hyps.append(pred)
    refs.append(it["clean"])

print("WER:", wer(refs, hyps))
print("CER:", cer(refs, hyps))
for r,h,n in zip(refs, hyps, [i["noisy"] for i in items]):
    print("NOISY:", n)
    print("REF  :", r)
    print("PRED :", h)
    print("----")

