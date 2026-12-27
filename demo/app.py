"""Bilingual (Urdu-English) chat demo for the CPT->SFT model, with the SFT-only model and Qwen's own
Instruct model to compare against.

  python demo/app.py                                     # local weights in outputs/, else the Hub copies; opens http://127.0.0.1:7860
  python demo/app.py --model "Ours=<hf-user>/<repo>"     # any model: a local folder or a Hugging Face Hub id
  python demo/app.py --share                             # temporary public link (gradio.live)
  python demo/app.py --hf-url <url> --report-url <url>   # extra links in the header

Two tabs: a chat with the model picked in the sidebar, and a side-by-side comparison of any two models.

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
HUB_COPIES = {                  # published fp16 copies, used when the local training output is not there
    "CPT → SFT (ours)": "alikhanlodhi/qwen2.5-0.5b-urdu-bilingual",
    "SFT only (no CPT)": "alikhanlodhi/qwen2.5-0.5b-urdu-sft-only",
}
HF_URL = "https://huggingface.co/alikhanlodhi/qwen2.5-0.5b-urdu-bilingual"
EXAMPLES = [  # (card label, prompt): the card shows the label, a click sends the prompt
    ("🇵🇰 Urdu QA · capital", "پاکستان کا دارالحکومت کون سا شہر ہے؟"),
    ("🩺 Urdu · health tips", "صحت مند رہنے کے لیے تین مشورے دیں۔"),
    ("🌍 English · climate", "What are the main causes of climate change? Answer briefly."),
    ("🔁 Urdu → English", "اس جملے کا انگریزی میں ترجمہ کریں: 'آج موسم بہت خوشگوار ہے۔'"),
    ("🔁 English → Urdu", "Translate into Urdu: 'Education is the key to a better future.'"),
    ("📰 Summarise Urdu news",
     "درج ذیل خبر کا مختصر خلاصہ لکھیں:\n\nلاہور میں آج صبح شدید دھند کے باعث موٹروے کو ٹریفک کے لیے بند کر دیا "
     "گیا۔ حکام کے مطابق حد نگاہ پچاس میٹر سے کم ہونے کی وجہ سے یہ فیصلہ کیا گیا اور مسافروں کو غیر ضروری سفر سے "
     "گریز کرنے کی ہدایت کی گئی ہے۔ محکمہ موسمیات کا کہنا ہے کہ دھند کا یہ سلسلہ اگلے تین دن تک جاری رہ سکتا ہے۔"),
]
# What the sidebar says about each default model. Scores: LLM-as-a-Judge, 70 held-out prompts, two judges,
# 1-10 (outputs/eval/judge/results.json); "right language" is the rule-based language-consistency check.
MODEL_INFO = {
    "CPT → SFT (ours)": dict(
        about="Qwen2.5-0.5B + 8k-token Urdu vocabulary, 140M tokens of continual pre-training "
              "(75% Urdu, 25% English), then bilingual chat fine-tuning.",
        score=4.55, ur=4.39, en=4.71, lang=100),
    "SFT only (no CPT)": dict(
        about="The base Qwen2.5-0.5B fine-tuned on the same bilingual chat data, without the Urdu vocabulary "
              "or continual pre-training (Experiment 2).",
        score=3.06, ur=2.21, en=3.91, lang=99),
    "Qwen2.5-0.5B-Instruct (baseline)": dict(
        about="Qwen's own instruction-tuned 0.5B model, unchanged.",
        score=2.46, ur=1.29, en=3.64, lang=83),
}
GITHUB_URL = "https://github.com/alikhanloodhe/Qwen-urdu-bilingual"
URDU_FONT = "Noto Nastaliq Urdu"
# Latin text uses Inter; Urdu letters are not in Inter, so the browser takes them from the Nastaliq font.
# Six fonts, all Font objects: Gradio 6 compares the list item by item with its built-in themes' lists and
# fails on a Font-vs-string pair when the lengths match (the Glass theme has five strings).
THEME = gr.themes.Soft(primary_hue="indigo", neutral_hue="slate",
                       font=[gr.themes.GoogleFont("Inter"), gr.themes.GoogleFont(URDU_FONT),
                             *map(gr.themes.Font, ("ui-sans-serif", "system-ui", "Segoe UI", "sans-serif"))])
# Every message picks its own direction from its first letter: Urdu right-to-left, English left-to-right.
CSS = """
.gradio-container { max-width: 1100px !important; margin: 0 auto !important; }
.message, .message *, textarea { unicode-bidi: plaintext; text-align: start; }
.message { font-size: 1.05em; line-height: 2; }
textarea { line-height: 1.9 !important; }
#hero h1 { font-size: 1.9em; margin: 0.2em 0 0.1em; }
#hero h1 .model { font-weight: 400; color: var(--body-text-color-subdued); font-size: 0.6em; margin-left: 0.4em; }
#hero .tagline { margin: 0 0 0.6em; color: var(--body-text-color-subdued); }
#hero .badges a { display: inline-block; margin: 0 0.4em 0.4em 0; padding: 0.2em 0.75em; border-radius: 999px;
  border: 1px solid var(--border-color-primary); text-decoration: none; font-size: 0.9em; }
#hero .badges a:hover { border-color: var(--color-accent); }
#hero .note { font-size: 0.85em; color: var(--body-text-color-subdued); background: var(--block-background-fill);
  border: 1px solid var(--border-color-primary); border-radius: 8px; padding: 0.4em 0.8em; margin-top: 0.3em; }
.model-info { font-size: 0.92em; }
.model-info .score { font-size: 1.25em; font-weight: 600; }
.cmp-col .label-wrap span { font-weight: 600; }
.examples .example { border: 1px solid var(--border-color-primary) !important; box-shadow: var(--shadow-drop); }
.examples .example:hover { border-color: var(--color-accent) !important; }
"""
WELCOME = (
    "<div style='text-align:center; opacity:0.8'>"
    "<h3 style='margin-bottom:0.3em'>Ask in Urdu or English · <bdi dir='rtl'>اردو یا انگریزی میں پوچھیں</bdi></h3>"
    "Follow-ups such as <i>“Now say it in English”</i> or <bdi dir='rtl'><i>“یہی بات اردو میں بتائیں”</i></bdi> "
    "switch the reply language. Pick a card below to start.</div>")


def header_html(hf_url: str | None, report_url: str | None) -> str:
    links = [("GitHub · code", GITHUB_URL), ("🤗 Model weights", hf_url), ("📄 Technical report", report_url)]
    badges = "".join(f"<a href='{u}' target='_blank' rel='noopener'>{t}</a>" for t, u in links if u)
    return (
        "<div id='hero'>"
        "<h1><bdi dir='rtl' lang='ur'>اردو</bdi>–English assistant<span class='model'>Qwen2.5-0.5B</span></h1>"
        "<p class='tagline'>Qwen2.5-0.5B adapted to Urdu by continual pre-training with an 8k-token Urdu vocabulary, "
        "then instruction-tuned on bilingual chat data.</p>"
        f"<div class='badges'>{badges}</div>"
        "<div class='note'>⚠️ A 0.5B research model from a course project: it can be wrong or make things up. "
        "Non-commercial use only.</div></div>")


def model_info_md(name: str) -> str:
    info = MODEL_INFO.get(name)
    if not info:
        return f"<div class='model-info'>Custom model: <code>{name}</code></div>"
    return (f"<div class='model-info'>{info['about']}<br><br>"
            f"<span class='score'>{info['score']:.2f} / 10</span> judge score<br>"
            f"Urdu {info['ur']:.2f} · English {info['en']:.2f} · right language {info['lang']}%</div>")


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


def make_app(models: Models, hf_url: str | None = None, report_url: str | None = None) -> gr.Blocks:
    names = list(models.paths)
    labels, prompts = [l for l, _ in EXAMPLES], [p for _, p in EXAMPLES]

    def stream(model_name, history, message, temperature, top_p, max_new_tokens, repetition_penalty):
        """Yields the reply so far, piece by piece."""
        if model_name not in models.loaded:
            gr.Info(f"Loading {model_name}… the first reply from a model takes a little longer.")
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

    def respond(message, history, model_name, *settings):
        message = text_of(message).strip()
        if not message:
            yield ""
            return
        yield from stream(model_name, history, message, *settings)

    def load_status(name):
        if name not in models.loaded:
            yield f"⏳ Loading **{name}**…"
            models.get(name)
        yield f"✅ Ready on {models.device}"

    def compare(message, hist_a, hist_b, name_a, name_b, *settings):
        message = text_of(message).strip()
        if not message:
            yield gr.skip(), hist_a, hist_b
            return
        hist_a, hist_b = list(hist_a or []), list(hist_b or [])
        prior_a, prior_b = list(hist_a), list(hist_b)
        hist_a += [{"role": "user", "content": message}, {"role": "assistant", "content": "…"}]
        hist_b += [{"role": "user", "content": message}, {"role": "assistant", "content": "⏳ waiting for the left model…"}]
        yield "", hist_a, hist_b
        for reply in stream(name_a, prior_a, message, *settings):   # one model at a time: both share the device
            hist_a[-1]["content"] = reply
            yield "", hist_a, hist_b
        hist_b[-1]["content"] = "…"
        yield "", hist_a, hist_b
        for reply in stream(name_b, prior_b, message, *settings):
            hist_b[-1]["content"] = reply
            yield "", hist_a, hist_b

    with gr.Blocks(title="Urdu–English Qwen2.5-0.5B") as app:
        with gr.Sidebar(open=True, width=320):
            gr.Markdown("### Chat model")
            model_name = gr.Dropdown(names, value=names[0], show_label=False)
            model_info = gr.HTML(model_info_md(names[0]))
            status = gr.Markdown("")
            with gr.Accordion("Decoding settings", open=False):
                temperature = gr.Slider(0.0, 1.5, value=0.7, step=0.05, label="Temperature (0 = greedy)")
                top_p = gr.Slider(0.1, 1.0, value=0.8, step=0.05, label="Top-p")
                max_new_tokens = gr.Slider(32, 1024, value=512, step=32, label="Max new tokens")
                repetition_penalty = gr.Slider(1.0, 1.5, value=1.1, step=0.01, label="Repetition penalty")
            gr.Markdown("<small>Defaults are the settings used for the LLM-as-a-Judge evaluation. "
                        "They apply to both tabs.</small>")
        settings = [temperature, top_p, max_new_tokens, repetition_penalty]

        gr.HTML(header_html(hf_url, report_url))
        with gr.Tabs():
            with gr.Tab("💬 Chat"):
                gr.ChatInterface(
                    respond,
                    additional_inputs=[model_name, *settings],
                    examples=[[p] for p in prompts],
                    example_labels=labels,
                    cache_examples=False,
                    chatbot=gr.Chatbot(height=540, show_label=False, buttons=["copy", "copy_all"],
                                       placeholder=WELCOME),
                    textbox=gr.Textbox(placeholder="اپنا سوال لکھیں… / Type your message…", lines=2,
                                       submit_btn=True),
                )
            with gr.Tab("⚖️ Compare two models"):
                gr.Markdown("One prompt, two models side by side. Each side keeps its own conversation; "
                            "the left model answers first.")
                with gr.Row():
                    with gr.Column(elem_classes="cmp-col"):
                        name_a = gr.Dropdown(names, value=names[0], label="Left model")
                        chat_a = gr.Chatbot(height=460, show_label=False, buttons=["copy"])
                    with gr.Column(elem_classes="cmp-col"):
                        name_b = gr.Dropdown(names, value=names[1] if len(names) > 1 else names[0],
                                             label="Right model")
                        chat_b = gr.Chatbot(height=460, show_label=False, buttons=["copy"])
                with gr.Row():
                    cmp_box = gr.Textbox(placeholder="اپنا سوال لکھیں… / Type your message…", lines=2,
                                         show_label=False, scale=5, submit_btn=True)
                    cmp_clear = gr.Button("🗑️ Clear", scale=0, min_width=100)
                gr.Examples([[p] for p in prompts], inputs=[cmp_box], example_labels=labels, label="Try one")

        model_name.change(model_info_md, model_name, model_info).then(load_status, model_name, status)
        app.load(load_status, model_name, status)
        cmp_box.submit(compare, [cmp_box, chat_a, chat_b, name_a, name_b, *settings], [cmp_box, chat_a, chat_b])
        cmp_clear.click(lambda: ([], []), None, [chat_a, chat_b])
        name_a.change(lambda: [], None, chat_a)    # a new model starts a new conversation
        name_b.change(lambda: [], None, chat_b)
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=[], metavar="NAME=PATH",
                    help="a model to offer (local folder or Hub id); repeat; default: our models + Instruct")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="also create a temporary public gradio.live link")
    ap.add_argument("--hf-url", default=HF_URL, help="link to the published weights, shown in the header")
    ap.add_argument("--report-url", help="link to the technical report, shown in the header")
    args = ap.parse_args()
    paths = dict(m.split("=", 1) for m in args.model) if args.model else dict(DEFAULT_MODELS)
    looks_local = lambda p: p.startswith((".", "/", "outputs"))
    missing = [n for n, p in paths.items() if looks_local(p) and not os.path.isdir(p)]
    for n in missing:
        if not args.model and n in HUB_COPIES:
            print(f"{n}: {paths[n]} not found, using the Hub copy {HUB_COPIES[n]}")
            paths[n] = HUB_COPIES[n]
        else:
            print(f"leaving out {n}: {paths.pop(n)} not found")
    if not paths:
        raise SystemExit("no models to serve")
    models = Models(paths)
    print(f"models: {paths} | device {models.device}")
    make_app(models, args.hf_url, args.report_url).queue().launch(
        server_name=args.host, server_port=args.port, share=args.share, theme=THEME, css=CSS)


if __name__ == "__main__":
    main()
