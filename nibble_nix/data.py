import random
import re

# Example synthetic OCR noise generator for EN+DE
def add_ocr_noise(text, p_sub=0.05, p_delete=0.01, p_space=0.01):
    # common substitutions
    subs = {'I':'1','l':'1','0':'O','O':'0','f':'r','rn':'m'}
    # umlauts
    umlauts = {'ä':'a','ö':'o','ü':'u','Ä':'A','Ö':'O','Ü':'U'}

    # apply character-level substitutions
    for orig, repl in subs.items():
        text = re.sub(orig, lambda m: repl if random.random() < p_sub else m.group(0), text)

    for orig, repl in umlauts.items():
        text = re.sub(orig, lambda m: repl if random.random() < p_sub else m.group(0), text)

    # random deletion
    text = ''.join([c for c in text if random.random() > p_delete])

    # random extra space
    words = text.split()
    for i in range(len(words)-1):
        if random.random() < p_space:
            words[i] += ' '
    return ' '.join(words)

# Example usage
clean_text = "Die Versicherungspolice ist gültig ab dem 01.01.2025."
noisy_text = add_ocr_noise(clean_text)
print(noisy_text)

