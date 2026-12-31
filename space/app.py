"""Hugging Face Space: Roman <-> Indic transliteration with the fine-tuned Gemma-3-1B.

Runs on CPU. Uses the same prompt and segmentation as training (common.py), greedy decoding.
Optional (on by default for Roman -> Indic): forbid tokens that contain letters of a script other than
the target script or Latin; this setting was chosen on the validation set (sentence CER 8.65 -> 8.30).
"""
import os
import unicodedata

import gradio as gr
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, LogitsProcessor, LogitsProcessorList

from common import END_OF_TURN, LANGS, Segmenter, extract_answer, in_script, target_script

MODEL_ID = os.environ.get("MODEL_ID", "divabhattacharya/gemma-3-1b-it-indic-translit")
ARM = os.environ.get("ARM", "N")  # must match how the model was trained

tok_json = hf_hub_download(MODEL_ID, "tokenizer.json")
seg = Segmenter(tok_json, ARM)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)
model.eval()
NAMES = {f"{name} ({code})": code for code, (name, _) in LANGS.items()}
VOCAB_SIZE = model.get_output_embeddings().weight.shape[0]
_masks = {}


def other_script_mask(script):
    """True for tokens to forbid: they contain a letter or mark of a script other than `script` or Latin."""
    if script not in _masks:
        bad = torch.zeros(VOCAB_SIZE, dtype=torch.bool)
        for piece, i in seg.vocab.items():
            if i >= VOCAB_SIZE or (piece.startswith("<") and piece.endswith(">")):
                continue  # special and byte-fallback tokens stay allowed
            for c in piece.replace("\u2581", " "):
                if (unicodedata.category(c)[0] in "LM" and not in_script(c, script)
                        and not unicodedata.name(c, "").startswith("LATIN")):
                    bad[i] = True
                    break
        _masks[script] = bad
    return _masks[script]


class BlockTokens(LogitsProcessor):
    def __init__(self, bad):
        self.bad = bad

    def __call__(self, input_ids, scores):
        return scores.masked_fill(self.bad, float("-inf"))


@torch.no_grad()
def transliterate(text, lang_label, direction_label, block_other_scripts=True):
    lang = NAMES[lang_label]
    d = "r2i" if direction_label.startswith("Roman") else "i2r"
    procs = LogitsProcessorList(
        [BlockTokens(other_script_mask(target_script(lang, d)))] if (block_other_scripts and d == "r2i") else [])
    outs = []
    for line in text.strip().splitlines():
        if not line.strip():
            continue
        ids = torch.tensor([seg.prompt_ids(lang, d, line)])
        n_src = len(seg.payload_ids(line))
        gen = model.generate(ids, max_new_tokens=min(512, 4 * n_src + 32), do_sample=False,
                             eos_token_id=[END_OF_TURN, 1], pad_token_id=0,
                             logits_processor=procs)
        outs.append(extract_answer(seg.decode(gen[0, ids.shape[1]:].tolist())))
    return "\n".join(outs)


demo = gr.Interface(
    fn=transliterate,
    inputs=[gr.Textbox(lines=3, label="Text (one sentence or word per line)", value="kl mil rhe h kya bro, 5 bje?"),
            gr.Dropdown(list(NAMES), value="Hindi (hi)", label="Language"),
            gr.Radio(["Roman -> Indic", "Indic -> Roman"], value="Roman -> Indic", label="Direction"),
            gr.Checkbox(value=True, label="Block letters of other Indic scripts (Roman -> Indic only)")],
    outputs=gr.Textbox(label="Transliteration"),
    title="Gemma-3-1B Roman <-> Indic transliteration (12 Dakshina languages)",
    description=("Full fine-tune of google/gemma-3-1b-it on the Dakshina dataset (12 languages, both directions). "
                 "Greedy decoding on a free CPU: a few seconds per word, longer for sentences."),
    examples=[["kl mil rhe h kya bro, 5 bje?", "Hindi (hi)", "Roman -> Indic", True],
              ["beej se tel nikala jaata hai.", "Hindi (hi)", "Roman -> Indic", True],
              ["ami tomake bhalobashi", "Bengali (bn)", "Roman -> Indic", True],
              ["मुझे कल सुबह दिल्ली जाना है", "Hindi (hi)", "Indic -> Roman", True]],
    cache_examples=False,
)

if __name__ == "__main__":
    demo.launch()
