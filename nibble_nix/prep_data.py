import json
from noise_gen import corrupt_sentence
from datasets import load_dataset
from tqdm import tqdm

# use name="sample-10BT" to use the 10BT sample
fw = load_dataset("epfml/FineWeb2-HQ", name="deu_Latn", split="train", streaming=True)

def read_clean_lines():
    with open('./clean_lines.txt', 'r') as f:
        yield from [l.strip() for l in f.readlines()]

def gen_dataset():
    idx = 0
    for sample in fw:
        if idx >= 100_000:
            break
        yield sample['text']
        idx += 1

    yield from read_clean_lines()


pairs = []
for i, s in tqdm(enumerate(gen_dataset()), total=108 + 100_000):
    for j in range(40):  # generate multiple noisy variants
        while True:
            noisy = corrupt_sentence(s)
            if noisy != s:
                pairs.append({"id": f"{i}_{j}", "noisy": noisy, "clean": s})
                break

# write JSONL for training
with open("german_pairs.jsonl", "w", encoding="utf-8") as f:
    for p in tqdm(pairs, total=108 + 100_000):
        f.write(json.dumps(p, ensure_ascii=False) + "\n")

print("Wrote", len(pairs), "pairs to german_pairs.jsonl")

