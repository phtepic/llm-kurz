#!/usr/bin/env python3
"""
Převod modelu z lekce 2 (rl.pt / sft.pt / base.pt + tokenizer.json) do formátu GGUF
pro LM Studio, Ollama nebo llama.cpp.

Naše architektura (RMSNorm, RoPE, GQA, QK-norm, SwiGLU, sdílený embedding, bez biasů)
je přesně architektura Qwen3. Stačí proto:
  1. přejmenovat váhy do formátu Hugging Face `Qwen3ForCausalLM` a dopsat config.json,
  2. převést tento HF adresář na GGUF konvertorem z llama.cpp.

Použití:
    pip install torch transformers safetensors sentencepiece numpy
    python export_gguf.py rl.pt tokenizer.json            # → llm-kurz.gguf
    python export_gguf.py rl.pt tokenizer.json --out muj.gguf --outtype f32

llama.cpp si skript sám naklonuje (potřebuje git), nebo mu cestu dej přes --llama-cpp.
Modely s MoE (n_experts > 0) převést neumí — Qwen3-MoE má jiné uspořádání expertů.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

# Chatová šablona (Jinja) — stejná jako v SFT: <|user|>…<|assistant|>…<|endoftext|>
CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}<|user|>{{ message['content'] }}<|assistant|>"
    "{% elif message['role'] == 'assistant' %}{{ message['content'] }}<|endoftext|>"
    "{% endif %}{% endfor %}"
)


def to_hf(ckpt_path: Path, tokenizer_path: Path, out_dir: Path) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg, sd = ckpt["cfg"], ckpt["model"]
    if cfg.get("n_experts", 0):
        sys.exit("Model s MoE (n_experts > 0) tento skript nepřevede.")

    # 1) přejmenování vah: náš název → název v HF Qwen3
    hf = {"model.embed_tokens.weight": sd["embed.weight"], "model.norm.weight": sd["norm.weight"]}
    for i in range(cfg["n_layer"]):
        p, q = f"blocks.{i}.", f"model.layers.{i}."
        hf[q + "input_layernorm.weight"] = sd[p + "attn_norm.weight"]
        hf[q + "post_attention_layernorm.weight"] = sd[p + "ffn_norm.weight"]
        for name in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
            hf[q + f"self_attn.{name}.weight"] = sd[p + f"attn.{name}.weight"]
        hf[q + "mlp.gate_proj.weight"] = sd[p + "ffn.gate.weight"]
        hf[q + "mlp.up_proj.weight"] = sd[p + "ffn.up.weight"]
        hf[q + "mlp.down_proj.weight"] = sd[p + "ffn.down.weight"]
    # lm_head neukládáme: je sdílený s embeddingem (tie_word_embeddings)

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file({k: v.float().contiguous() for k, v in hf.items()}, out_dir / "model.safetensors")

    # 2) tokenizer + speciální tokeny
    shutil.copy(tokenizer_path, out_dir / "tokenizer.json")
    vocab = json.loads(Path(tokenizer_path).read_text(encoding="utf-8"))
    special = {t["content"]: t["id"] for t in vocab["added_tokens"]}
    eot = special["<|endoftext|>"]

    (out_dir / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>", "pad_token": "<|endoftext|>",
        "add_bos_token": False,
        "model_max_length": cfg["block_size"],
        "chat_template": CHAT_TEMPLATE,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # 3) config.json — hyperparametry ve slovníku HF
    head_dim = cfg["n_embd"] // cfg["n_head"]
    (out_dir / "config.json").write_text(json.dumps({
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "vocab_size": cfg["vocab_size"],
        "hidden_size": cfg["n_embd"],
        "intermediate_size": cfg["ffn_hidden"],
        "num_hidden_layers": cfg["n_layer"],
        "num_attention_heads": cfg["n_head"],
        "num_key_value_heads": cfg["n_kv_head"],
        "head_dim": head_dim,
        "max_position_embeddings": cfg["block_size"],
        "rope_theta": cfg["rope_theta"],
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "attention_bias": False,
        "tie_word_embeddings": True,
        "use_sliding_window": False,
        "bos_token_id": eot, "eos_token_id": eot, "pad_token_id": eot,
        "torch_dtype": "float32",
    }, indent=2), encoding="utf-8")
    (out_dir / "generation_config.json").write_text(json.dumps({
        "bos_token_id": eot, "eos_token_id": eot, "pad_token_id": eot,
        "do_sample": True, "temperature": 0.7, "top_p": 0.95,
    }, indent=2), encoding="utf-8")
    print(f"HF model (Qwen3) uložen do {out_dir}/")


def to_gguf(hf_dir: Path, out_file: Path, outtype: str, llama_cpp: Path) -> None:
    if not (llama_cpp / "convert_hf_to_gguf.py").exists():
        print(f"Klonuji llama.cpp do {llama_cpp} …")
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp", str(llama_cpp)], check=True)

    sys.path.insert(0, str(llama_cpp))
    import convert_hf_to_gguf  # noqa: E402  (přidá si i gguf-py do sys.path)
    from conversion.base import TextModel

    # Konvertor pozná pre-tokenizer podle hashe tokenizace testovacího textu. Náš tokenizer je
    # natrénovaný od nuly, takže hash nezná — ale pre-tokenizace (regex) je stejná jako u GPT-2.
    TextModel.get_vocab_base_pre = lambda self, tokenizer: "gpt-2"

    sys.argv = ["convert_hf_to_gguf.py", str(hf_dir), "--outfile", str(out_file), "--outtype", outtype]
    convert_hf_to_gguf.main()
    print(f"\nHotovo: {out_file} ({out_file.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", type=Path, help="rl.pt / sft.pt / base.pt z lekce 2")
    ap.add_argument("tokenizer", type=Path, help="tokenizer.json z lekce 2")
    ap.add_argument("--out", type=Path, default=Path("llm-kurz.gguf"))
    ap.add_argument("--outtype", default="f16", choices=["f32", "f16", "bf16", "q8_0"])
    ap.add_argument("--hf-dir", type=Path, default=Path("hf_model"), help="kam uložit mezikrok ve formátu HF")
    ap.add_argument("--llama-cpp", type=Path, default=Path("llama.cpp"))
    args = ap.parse_args()

    to_hf(args.checkpoint, args.tokenizer, args.hf_dir)
    to_gguf(args.hf_dir, args.out, args.outtype, args.llama_cpp)


if __name__ == "__main__":
    main()
