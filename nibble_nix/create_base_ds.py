import json
from datasets import load_dataset
from tqdm import tqdm

# use name="sample-10BT" to use the 10BT sample
fw = load_dataset("epfml/FineWeb2-HQ", name="deu_Latn", split="train", streaming=True)

def read_clean_lines():
    with open('./clean_lines_base.txt', 'r') as f:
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


with open('clean_lines.txt', 'w') as f:
    for i, s in tqdm(enumerate(gen_dataset()), total=108 + 100_000):
        f.write(f'{s}\n')

