import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

parser = argparse.ArgumentParser()
parser.add_argument("--model-path", required=True)
parser.add_argument("--revision", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--question", default="What is the capital of France? Answer in one word.")
args = parser.parse_args()

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "This is background context. " * 24
     + args.question},
]
torch.manual_seed(42)
tokenizer = AutoTokenizer.from_pretrained(args.model_path)
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to("cuda:0")
model = AutoModelForCausalLM.from_pretrained(
    args.model_path, torch_dtype=torch.bfloat16, attn_implementation="eager"
).to("cuda:0").eval()
with torch.inference_mode():
    result = model.generate(
        **inputs, do_sample=False, max_new_tokens=32,
        temperature=1.0, top_p=1.0, top_k=50,
        eos_token_id=model.config.eos_token_id, pad_token_id=model.config.eos_token_id,
    )
prompt_tokens = inputs["input_ids"][0].tolist()
completion_tokens = result[0, len(prompt_tokens):].tolist()
eos = model.config.eos_token_id
eos_ids = eos if isinstance(eos, list) else [eos]
if completion_tokens and completion_tokens[-1] in eos_ids:
    completion_tokens.pop()
output = Path(args.output)
output.write_text(
    " ".join(map(str, prompt_tokens)) + "\n"
    + " ".join(map(str, completion_tokens)) + "\n"
)
metadata = {
    "model_id": "Qwen/Qwen2.5-0.5B-Instruct", "revision": args.revision,
    "torch": torch.__version__, "cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0), "dtype": "bfloat16",
    "attention": "eager", "prompt": prompt,
    "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
    "text": tokenizer.decode(completion_tokens, skip_special_tokens=True),
}
output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
print(json.dumps({k: v for k, v in metadata.items() if k not in ("prompt", "prompt_tokens")}, indent=2))
