"""Shared pieces: languages, the prompt, token segmentation and text normalisation.

Everything that training, inference and evaluation must agree on lives here, so the
three scripts cannot drift apart.
"""
import json
import unicodedata

# Dakshina language code -> (language name, script name used in the prompt)
LANGS = {
    "bn": ("Bengali", "Bengali"),
    "gu": ("Gujarati", "Gujarati"),
    "hi": ("Hindi", "Devanagari"),
    "kn": ("Kannada", "Kannada"),
    "ml": ("Malayalam", "Malayalam"),
    "mr": ("Marathi", "Devanagari"),
    "pa": ("Punjabi", "Gurmukhi"),
    "sd": ("Sindhi", "Perso-Arabic"),
    "si": ("Sinhala", "Sinhala"),
    "ta": ("Tamil", "Tamil"),
    "te": ("Telugu", "Telugu"),
    "ur": ("Urdu", "Perso-Arabic"),
}

# Unicode blocks of each native script (used for script checks and constrained decoding)
SCRIPT_RANGES = {
    "Devanagari": [(0x0900, 0x097F), (0xA8E0, 0xA8FF)],
    "Bengali": [(0x0980, 0x09FF)],
    "Gurmukhi": [(0x0A00, 0x0A7F)],
    "Gujarati": [(0x0A80, 0x0AFF)],
    "Tamil": [(0x0B80, 0x0BFF)],
    "Telugu": [(0x0C00, 0x0C7F)],
    "Kannada": [(0x0C80, 0x0CFF)],
    "Malayalam": [(0x0D00, 0x0D7F)],
    "Sinhala": [(0x0D80, 0x0DFF)],
    "Perso-Arabic": [(0x0600, 0x06FF), (0x0750, 0x077F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF)],
}

DIRECTIONS = ("r2i", "i2r")  # roman -> indic, indic -> roman
LEVELS = ("word", "sentence")

# Gemma-3 special token ids (checked against tokenizer.json)
BOS, START_OF_TURN, END_OF_TURN = 2, 105, 106


def instruction(lang, direction):
    """The task instruction. The same text is used for the base model and the fine-tuned model."""
    name, script = LANGS[lang]
    if direction == "r2i":
        return (f"Transliterate this romanized {name} text into {script} script. "
                f"Reply with the transliteration only.")
    return (f"Transliterate this {name} text from {script} script into Latin script "
            f"(romanized {name}). Reply with the transliteration only.")


def in_script(ch, script):
    """True if character ch belongs to the given native script (or is Latin a-z for 'Latin')."""
    if script == "Latin":
        return "a" <= ch.lower() <= "z"
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in SCRIPT_RANGES[script])


def target_script(lang, direction):
    return LANGS[lang][1] if direction == "r2i" else "Latin"


class Segmenter:
    """Turns text into token ids in one of two ways, using Gemma's own vocabulary.

    arm "N": Gemma's normal subword tokenizer (e.g. 'namaste' -> 'nam' + 'aste').
    arm "C": one token per character. Almost every Dakshina character is already a
             single token in Gemma's 262k vocabulary; a character that is not is written
             as its UTF-8 byte tokens <0xNN>. A space becomes the SentencePiece space '▁'.
    No new tokens or parameters are added in either arm.
    """

    def __init__(self, tokenizer_json, arm):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(tokenizer_json)
        self.vocab = self.tok.get_vocab()
        assert arm in ("N", "C"), arm
        self.arm = arm
        self._cache = {}
        assert self.vocab["<bos>"] == BOS and self.vocab["<start_of_turn>"] == START_OF_TURN
        assert self.vocab["<end_of_turn>"] == END_OF_TURN

    def text_ids(self, s):
        """Normal tokenisation, no special tokens added."""
        return self.tok.encode(s, add_special_tokens=False).ids

    def payload_ids(self, s):
        if self.arm == "N":
            return self.text_ids(s)
        ids = []
        for ch in s:
            piece = "\u2581" if ch == " " else ch
            if piece in self.vocab:
                ids.append(self.vocab[piece])
            else:
                ids += [self.vocab[f"<0x{b:02X}>"] for b in ch.encode("utf-8")]
        return ids

    def prompt_ids(self, lang, direction, src):
        """<bos><start_of_turn>user\\n{instruction}\\n\\n{src}<end_of_turn>\\n<start_of_turn>model\\n

        This is exactly Gemma's chat template. Only the payload src is segmented by the arm.
        """
        key = (lang, direction)
        if key not in self._cache:  # the head and tail only depend on (language, direction)
            head = [BOS, START_OF_TURN] + self.text_ids("user\n" + instruction(lang, direction) + "\n\n")
            tail = [END_OF_TURN] + self.text_ids("\n") + [START_OF_TURN] + self.text_ids("model\n")
            self._cache[key] = (head, tail)
        head, tail = self._cache[key]
        return head + self.payload_ids(src.strip()) + tail

    def answer_ids(self, tgt):
        """The model's reply: the target text followed by <end_of_turn> (the stop token)."""
        return self.payload_ids(tgt.strip()) + [END_OF_TURN]

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True)


def normalize(s, roman):
    """Evaluation normalisation (applied to hypothesis and reference alike):
    Unicode NFC, lowercase for Latin script, every punctuation character (Unicode category P,
    which includes the danda and Arabic comma) replaced by a space, then whitespace collapsed.
    """
    s = unicodedata.normalize("NFC", s)
    if roman:
        s = s.lower()
    s = "".join(" " if unicodedata.category(c).startswith("P") else c for c in s)
    return " ".join(s.split())


def extract_answer(text):
    """Take the first non-empty line of a reply and strip wrapping quotes/markdown.
    The fine-tuned model already answers with one clean line; this only matters for the base model."""
    for line in text.splitlines():
        line = line.strip().strip("`*\"'“”‘’ ").strip()
        if line:
            return line
    return ""


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
