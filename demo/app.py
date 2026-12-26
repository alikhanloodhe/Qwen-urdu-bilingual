"""Bilingual (Urdu-English) chat demo for the CPT->SFT model, with the SFT-only model and Qwen's own
Instruct model to compare against.

  python demo/app.py                                     # local weights in outputs/, opens http://127.0.0.1:7860
  python demo/app.py --model "Ours=<hf-user>/<repo>"     # any model: a local folder or a Hugging Face Hub id
  python demo/app.py --share                             # temporary public link (gradio.live)

Models are loaded when first picked, then kept in memory. Every model gets the same ChatML conversation
and system prompt it was fine-tuned with; the decoding defaults are the ones used for the LLM-as-a-Judge
evaluation (Qwen2.5-Instruct's recommended sampling settings).
"""
import argparse
import os
import threading

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

SYSTEM_PROMPT = "You are a helpful assistant."
MAX_PROMPT_TOKENS = 1536        # SFT used 1024-token examples; older turns are dropped beyond this
DEFAULT_MODELS = {              # name -> local folder or Hub id; a missing local folder is left out
    "CPT → SFT (ours)": "outputs/kaggle/sft_models/runs/sft_cpt/final",
    "SFT only (no CPT)": "outputs/kaggle/sft_models/runs/sft_only/final",
    "Qwen2.5-0.5B-Instruct (baseline)": "Qwen/Qwen2.5-0.5B-Instruct",
}
EXAMPLES = [
    "پاکستان کا دارالحکومت کون سا شہر ہے؟",
    "صحت مند رہنے کے لیے تین مشورے دیں۔",
    "What are the main causes of climate change? Answer briefly.",
    "اس جملے کا انگریزی میں ترجمہ کریں: 'آج موسم بہت خوشگوار ہے۔'",
    "Translate into Urdu: 'Education is the key to a better future.'",
    "درج ذیل خبر کا مختصر خلاصہ لکھیں:\n\nلاہور میں آج صبح شدید دھند کے باعث موٹروے کو ٹریفک کے لیے بند کر دیا "
    "گیا۔ حکام کے مطابق حد نگاہ پچاس میٹر سے کم ہونے کی وجہ سے یہ فیصلہ کیا گیا اور مسافروں کو غیر ضروری سفر سے "
    "گریز کرنے کی ہدایت کی گئی ہے۔ محکمہ موسمیات کا کہنا ہے کہ دھند کا یہ سلسلہ اگلے تین دن تک جاری رہ سکتا ہے۔",
]
# Every message picks its own direction from its first letter: Urdu right-to-left, English left-to-right.
CSS = """
.message, .message *, textarea { unicode-bidi: plaintext; text-align: start; }
.message { font-size: 1.05em; line-height: 1.7; }
"""


def pick_device():
    if torch.cuda.is_available():
        return "cuda", torch.float16
    if torch.backends.mps.is_available():
        return "mps", torch.float32
    return "cpu", torch.float32


class Models:
    """Loads each model the first time it is chosen and keeps it."""

    def __init__(self, paths: dict):
        self.paths, self.loaded, self.lock = paths, {}, threading.Lock()
        self.device, self.dtype = pick_device()

    def get(self, name: str):
        with self.lock:
            if name not in self.loaded:
                path = self.paths[name]
                tok = AutoTokenizer.from_pretrained(path)
                model = AutoModelForCausalLM.from_pretrained(path, dtype=self.dtype).to(self.device).eval()
                stop = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")]
                self.loaded[name] = (tok, model, stop)
            return self.loaded[name]


def text_of(content) -> str:
    """Gradio message content: a string, or a list of parts such as {"type": "text", "text": ...}."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        return content.get("text") or ""
    if isinstance(content, (list, tuple)):
        return "".join(text_of(c) for c in content)
    return ""


def build_prompt(tok, history: list, message: str) -> str:
    turns = [{"role": m["role"], "content": text_of(m["content"])} for m in history
             if m.get("role") in ("user", "assistant") and text_of(m.get("content"))]
    turns.append({"role": "user", "content": message})
    while True:            # drop the oldest exchange until the conversation fits
        text = tok.apply_chat_template([{"role": "system", "content": SYSTEM_PROMPT}, *turns],
                                       tokenize=False, add_generation_prompt=True)
        if len(turns) <= 1 or len(tok(text)["input_ids"]) <= MAX_PROMPT_TOKENS:
            return text
        turns = turns[2:] if len(turns) > 2 else turns[1:]


def make_app(models: Models) -> gr.Blocks:
    names = list(models.paths)

    def respond(message, history, model_name, temperature, top_p, max_new_tokens, repetition_penalty):
        message = text_of(message).strip()
        if not message:
            yield ""
            return
        tok, model, stop = models.get(model_name)
        enc = tok(build_prompt(tok, history, message), return_tensors="pt", add_special_tokens=False).to(models.device)
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True, timeout=120)
        sample = temperature > 0
        kwargs = dict(**enc, streamer=streamer, max_new_tokens=int(max_new_tokens), do_sample=sample,
                      repetition_penalty=repetition_penalty, eos_token_id=stop, pad_token_id=tok.pad_token_id,
                      temperature=temperature if sample else None, top_p=top_p if sample else None,
                      top_k=20 if sample else None)
        threading.Thread(target=model.generate, kwargs=kwargs, daemon=True).start()
        reply = ""
        for piece in streamer:
            reply += piece
            yield reply

    with gr.Blocks(title="Urdu–English Qwen2.5-0.5B") as app:
        gr.Markdown(
            "# اردو–English assistant · Qwen2.5-0.5B\n"
            "Qwen2.5-0.5B adapted to Urdu by continual pre-training (with an 8k-token Urdu vocabulary) and "
            "then instruction-tuned on bilingual chat data. Ask in Urdu or English; follow-ups such as "
            "*“Now say it in English”* / *“یہی بات اردو میں بتائیں”* switch the reply language. "
            "Switch models below to compare with the SFT-only model and with Qwen's own Instruct model.\n\n"
            "*A 0.5B research model for a course project: it can be wrong or make things up. "
            "Non-commercial use only.*")
        with gr.Row():
            model_name = gr.Dropdown(names, value=names[0], label="Model", scale=2)
        with gr.Accordion("Decoding settings", open=False):
            temperature = gr.Slider(0.0, 1.5, value=0.7, step=0.05, label="Temperature (0 = greedy)")
            top_p = gr.Slider(0.1, 1.0, value=0.8, step=0.05, label="Top-p")
            max_new_tokens = gr.Slider(32, 1024, value=512, step=32, label="Max new tokens")
            repetition_penalty = gr.Slider(1.0, 1.5, value=1.1, step=0.01, label="Repetition penalty")
        gr.ChatInterface(
            respond,
            additional_inputs=[model_name, temperature, top_p, max_new_tokens, repetition_penalty],
            examples=[[e] for e in EXAMPLES],
            cache_examples=False,
            chatbot=gr.Chatbot(height=520, label="Chat"),
            textbox=gr.Textbox(placeholder="اپنا سوال لکھیں… / Type your message…", lines=2, submit_btn=True),
        )
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=[], metavar="NAME=PATH",
                    help="a model to offer (local folder or Hub id); repeat; default: our models + Instruct")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="also create a temporary public gradio.live link")
    args = ap.parse_args()
    paths = dict(m.split("=", 1) for m in args.model) if args.model else dict(DEFAULT_MODELS)
    looks_local = lambda p: p.startswith((".", "/", "outputs"))
    missing = [n for n, p in paths.items() if looks_local(p) and not os.path.isdir(p)]
    for n in missing:
        print(f"leaving out {n}: {paths.pop(n)} not found")
    if not paths:
        raise SystemExit("no models to serve")
    models = Models(paths)
    print(f"models: {paths} | device {models.device}")
    make_app(models).queue().launch(server_name=args.host, server_port=args.port, share=args.share, css=CSS)


if __name__ == "__main__":
    main()
