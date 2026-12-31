"""Turn clean Dakshina romanizations into chat-style romanizations ("kal mil rahe hain" -> "kl mil rhe h").

Used for two things:
  1. a stress test: chat-style versions of the TEST sentences (references stay the original
     native sentences), to measure how much the models degrade on real-world typing;
  2. noise augmentation for a separate "chat" model (applied to TRAINING inputs only).

The rules are written from common Hinglish/Urdu chat habits (vowel dropping, short forms).
They are a simple, documented approximation, not a model of real chat data.
"""
import argparse
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl, write_jsonl  # noqa: E402

# Short forms seen in Hindi/Urdu chat. Each word maps to the variants people type.
SHORT = {
    "hai": ["h", "hai", "he"], "hain": ["h", "hn", "hai"], "hoon": ["hu", "hun"], "hun": ["hu"],
    "nahi": ["nhi", "nai", "ni"], "nahin": ["nhi", "nai"], "kya": ["kya", "kia", "ky"],
    "kyun": ["kyu", "q"], "kyon": ["kyu", "q"], "mein": ["me", "mai", "m"], "main": ["mai", "me"],
    "raha": ["rha"], "rahi": ["rhi"], "rahe": ["rhe"], "kal": ["kl"], "baje": ["bje"],
    "aur": ["or", "aur"], "kar": ["kr"], "karna": ["krna"], "karo": ["kro"], "karke": ["krke"],
    "karta": ["krta"], "karte": ["krte"], "kuch": ["kuch", "kch"], "bahut": ["bht", "bahot", "bohot"],
    "accha": ["acha", "achha"], "achha": ["acha"], "theek": ["thik", "thk"], "sab": ["sb"],
    "ke": ["k", "ke"], "tum": ["tm"], "hum": ["hm"], "mujhe": ["mjhe", "mujhe"],
    "tumhe": ["tmhe"], "yaar": ["yr", "yaar"], "abhi": ["abhi", "abi"], "bhi": ["bhi", "b"],
    "lekin": ["lkn", "lekin"], "matlab": ["mtlb"], "samajh": ["smjh"], "pata": ["pta"],
    "sakta": ["skta"], "sakte": ["skte"], "chahiye": ["chahiye", "chaiye", "chahie"],
    "kaise": ["kaise", "kese", "kse"], "kab": ["kb"], "jab": ["jb"], "tab": ["tb"], "par": ["pr", "pe"],
}
VOWELS = set("aeiou")


def drop_inner_a(word, rng, p):
    """Remove 'a' inside a word with probability p (first and last letters kept): 'milenge' stays,
    'karna' -> 'krna', 'samajh' -> 'smjh'."""
    if len(word) <= 3:
        return word
    out = [word[0]]
    for i in range(1, len(word) - 1):
        c = word[i]
        if c == "a" and word[i - 1] not in VOWELS and rng.random() < p:
            continue
        out.append(c)
    out.append(word[-1])
    return "".join(out)


def chatify(text, rng, p_short=0.8, p_drop=0.5, p_vowel_merge=0.5):
    words = []
    for w in text.lower().split():
        m = re.match(r"^(\W*)(.*?)(\W*)$", w)              # keep punctuation around the word
        pre, core, post = m.groups()
        if core in SHORT and rng.random() < p_short:
            core = rng.choice(SHORT[core])
        else:
            if rng.random() < p_vowel_merge:
                core = core.replace("aa", "a").replace("ee", "i").replace("oo", "u")
            core = drop_inner_a(core, rng, p_drop)
        words.append(pre + core + post)
    return " ".join(words)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="test.jsonl (eval rows) or train.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--langs", default="hi,ur,mr,pa")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--real_tsv", default="", help="also build the hand-written chat set from this TSV")
    ap.add_argument("--augment_train", action="store_true",
                    help="write train rows + chat-style copies of the Roman->Indic inputs of --langs")
    args = ap.parse_args()
    if args.augment_train:
        rng = random.Random(args.seed)
        keep = set(args.langs.split(","))
        rows = read_jsonl(args.data)
        extra = []
        for r in rows:
            if r["lang"] in keep and r["dir"] == "r2i":
                noisy = chatify(r["src"], rng)
                if noisy != r["src"].lower() and (r["level"] == "sentence" or rng.random() < 0.5):
                    extra.append(dict(r, src=noisy, noisy=True))
        write_jsonl(args.out, rows + extra)
        print(len(rows), "clean rows +", len(extra), "chat-style copies")
        return
    if args.real_tsv:
        rows = build_real_chat(args.real_tsv, args.out)
        print(len(rows), "hand-written rows, e.g.", rows[1]["refs"])
        return
    rng = random.Random(args.seed)
    keep = set(args.langs.split(","))
    rows = [r for r in read_jsonl(args.data) if r["lang"] in keep and r["dir"] == "r2i" and r["level"] == "sentence"]
    out = [dict(r, src=chatify(r["src"], rng), clean_src=r["src"]) for r in rows]
    write_jsonl(args.out, out)
    for r in out[:5]:
        print(r["clean_src"], "->", r["src"])
    print(len(out), "rows")



def spelling_variants(native):
    """Accepted Hindi spellings that differ only in chandrabindu/anusvara (हूँ/हूं) or nukta (फ़ोन/फोन)."""
    out = {native, native.replace("\u0901", "\u0902")}
    out |= {v.replace("\u093c", "") for v in out}
    return sorted(out, key=lambda v: (v != native, v))


def build_real_chat(tsv, out):
    """The hand-written chat set: roman<TAB>native per line -> eval rows with spelling variants as refs."""
    rows = []
    with open(tsv, encoding="utf-8") as f:
        for i, line in enumerate(l for l in f if l.strip()):
            roman, native = line.rstrip("\n").split("\t")
            rows.append({"id": f"hi-chatreal-{i}", "lang": "hi", "dir": "r2i", "level": "sentence",
                         "src": roman, "refs": spelling_variants(native)})
    write_jsonl(out, rows)
    return rows


if __name__ == "__main__":
    main()
