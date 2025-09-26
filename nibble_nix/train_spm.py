# train_spm.py
import sentencepiece as spm

vocab_size = 8000

spm.SentencePieceTrainer.train(
    input='clean_lines.txt',
    model_prefix='spm_de',
    vocab_size=vocab_size,                 # <= the max your data can support
    model_type='unigram',
    character_coverage=0.9995,
    unk_id=0,                       # default unknown token id
    pad_id=1,                       # ensure pad token exists
    bos_id=2,
    eos_id=3,
    train_extremely_large_corpus=False
)
print(f"Trained spm_de.model and spm_de.vocab (vocab_size={vocab_size}).")
