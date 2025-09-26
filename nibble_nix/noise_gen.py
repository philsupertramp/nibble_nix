import random
import unicodedata

# QWERTZ adjacency map (partial, just the most common neighbors)
QWERTZ_NEIGHBORS = {
    'q': ['w', 'a'], 'w': ['q','e','s'], 'e': ['w','r','d'],
    'r': ['e','t'], 't': ['r','z','g'], 'z': ['t','u','s','a'],
    'u': ['z','i'], 'i': ['u','o','k'], 'o': ['i','p','l'],
    'p': ['o','ä'], 'a': ['q','s','y','ä'], 's': ['a','w','d','x'],
    'd': ['s','e','f','c'], 'f': ['d','g','v'], 'g': ['f','h','b'],
    'h': ['g','j','n'], 'j': ['h','k','m'], 'k': ['j','l'], 'l': ['k','ö'],
    'y': ['x','t','u'], 'x': ['y','s','c'], 'c': ['x','v','d'],
    'v': ['c','b','f'], 'b': ['v','n','g'], 'n': ['b','m','h'],
    'm': ['n','j'], 'ä': ['p','l'], 'ö': ['l'], 'ß': ['s']
}

def remove_diacritics(s):
    return ''.join(ch for ch in unicodedata.normalize('NFKD', s) if not unicodedata.combining(ch))

def random_substitution_qwertz(token, p=0.06):
    if random.random() > p: return token
    i = random.randrange(len(token))
    ch = token[i]
    lower = ch.lower()
    if lower in QWERTZ_NEIGHBORS:
        replacement = random.choice(QWERTZ_NEIGHBORS[lower])
        if ch.isupper(): replacement = replacement.upper()
        return token[:i] + replacement + token[i+1:]
    return token

def random_transpose(token, p=0.06):
    if len(token) < 2 or random.random() > p: return token
    i = random.randrange(len(token)-1)
    lst = list(token)
    lst[i], lst[i+1] = lst[i+1], lst[i]
    return ''.join(lst)

def random_delete(token, p=0.04):
    if len(token) == 0 or random.random() > p: return token
    i = random.randrange(len(token))
    return token[:i] + token[i+1:]

def random_insert(token, p=0.03):
    if random.random() > p: return token
    i = random.randrange(len(token)+1)
    ch = random.choice('abcdefghijklmnopqrstuvwxyzäöüß')
    return token[:i] + ch + token[i:]

def random_repeat(token, p=0.02):
    if len(token) == 0 or random.random() > p: return token
    i = random.randrange(len(token))
    return token[:i] + token[i]*random.randint(2,4) + token[i+1:]

def apply_noise_to_word(w):
    # choose a sequence of ops
    ops = [random_substitution_qwertz, random_transpose, random_delete, random_insert, random_repeat]
    for op in ops:
        w = op(w)
    return w

def corrupt_sentence(sent, prob_word_noise=0.18, remove_diac_prob=0.03):
    tokens = sent.split()
    out = []
    for t in tokens:
        if random.random() < prob_word_noise:
            out.append(apply_noise_to_word(t))
        else:
            out.append(t)
    res = ' '.join(out)
    # occasionally remove diacritics on whole sentence
    if random.random() < remove_diac_prob:
        res = remove_diacritics(res)
    return res

if __name__ == "__main__":
    examples = [
        "Das ist ein Beispiel für einen deutschen Satz.",
        "Die schnelle braune Füchsin springt über den faulen Hund."
    ]
    for s in examples:
        print("CLEAN:", s)
        for _ in range(4):
            print("NOISY:", corrupt_sentence(s))
        print()

