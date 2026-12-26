
import torch
import gradio as gr
from transformers import GPT2Tokenizer, GPT2LMHeadModel

MODEL_PATH = "./research_title_generator"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

tokenizer = GPT2Tokenizer.from_pretrained(MODEL_PATH)
model = GPT2LMHeadModel.from_pretrained(MODEL_PATH)

model.config.pad_token_id = tokenizer.eos_token_id
model.to(device)
model.eval()


def generate_title(abstract):
    if not abstract or not abstract.strip():
        return "Please enter a research abstract."

    prompt = "Abstract: " + abstract.strip() + "\nTitle:"

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=210
    ).to(device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=40,
            num_beams=4,
            no_repeat_ngram_size=2,
            early_stopping=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id
        )

    generated_tokens = output[0][inputs["input_ids"].shape[1]:]

    return tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()


demo = gr.Interface(
    fn=generate_title,
    inputs=gr.Textbox(
        lines=10,
        label="Research Abstract",
        placeholder="Paste your scientific abstract here..."
    ),
    outputs=gr.Textbox(label="Generated Research Title"),
    title="Research Paper Title Generator",
    description="Generate scientific paper titles using fine-tuned GPT-2."
)

if __name__ == "__main__":
    demo.launch()
