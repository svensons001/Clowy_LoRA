# Clowy LoRA — experimental

A small LoRA adapter that gives **Qwen/Qwen3.5-2B** the writing voice of *Clowy*, a
personal OpenClaw agent: short German answers, "check first, then act", no template
bullet lists, explicit statements about what was **not** changed.

**Experimental.** This is a style experiment, not a product and not a knowledge base.
Treat every number, path and repository name it produces as unverified.

## What it is

| | |
|---|---|
| Base model | `Qwen/Qwen3.5-2B` |
| Method | LoRA, r=32, alpha=64, dropout 0.05, all linear layers |
| Training data | 958 conversations / 1,087 windows · 947,825 tokens (698,709 supervised) |
| Steps | 204 (3 epochs), batch 1 × grad-accum 8, lr 1e-4, cosine |
| Loss | 1.93 |
| Hardware | one AMD Navi 33 (gfx1102) on ROCm 6.4, bf16, peak 11.4 GB VRAM |
| Adapter size | 84 MB (`adapter_model.safetensors`) |

Loss was computed on assistant tokens only, so the model learns how Clowy answers,
not how the owner asks.

## What it does well

* keeps answers short
* starts with a check instead of a guess ("Ich prüfe zuerst …")
* says what it did **not** change
* drops generic bullet-list answers

Measured on 20 fixed questions against the untouched base model: answers 25 % shorter,
"Ich prüfe …" in 9 of 20 answers (base: 0), bullet lists down from 17 to 7.

## What it does badly

* **invents specifics** — numbers, file paths, repository names; the *form* of a sourced
  claim is learned, the truth behind it is not
* repeats itself in longer answers
* knows nothing about the owner's environment; that lives in retrieval, not in weights
* 2B parameters: no tool use, no reasoning depth

## Usage

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-2B", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3.5-2B", dtype="bfloat16", trust_remote_code=True
)
model = PeftModel.from_pretrained(model, "./clowy-lora").merge_and_unload()

messages = [{"role": "user", "content": "Ein Dienst meldet HTTP 429. Was tust du?"}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt")
out = model.generate(**inputs, max_new_tokens=200, temperature=0.35, top_p=0.9,
                     repetition_penalty=1.12)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

Sampling matters: `temperature 0.35`, `top_p 0.9`, `repetition_penalty 1.12`, and stop at
`<|im_end|>`. Without those it loops.

### Ollama

Convert the merged model with **llama.cpp v0.8.0**. Current llama.cpp writes a fused
`blk.N.ssm_beta_alpha` tensor for the `qwen35` architecture that Ollama's bundled runtime
(v0.8.0) cannot load — the model then fails with `tensor 'blk.0.ssm_beta.weight' not found`.

```bash
python3 convert_hf_to_gguf.py ./merged --outfile clowy-f16.gguf --outtype f16
llama-quantize clowy-f16.gguf clowy-q8_0.gguf q8_0
ollama create clowy-lora -f Modelfile
```

## Not included

The training data is **not** in this repository: it consists of private conversations.
Only the adapter weights are published.

## Licence

MIT, © 2026 Sven Hotzkow
