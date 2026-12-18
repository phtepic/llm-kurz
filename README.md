# LLM kurz — jak fungují velké jazykové modely, od nuly

Série Jupyter notebooků pro Google Colab, ve kterých stavíme jazykové modely vlastníma rukama — bez černých skříněk, s odvozením matematiky a komentáři v češtině.

## Lekce

| # | Téma | Otevřít |
|---|---|---|
| 1 | **Vlastní GPT od nuly** — tokenizace po znacích, self-attention, Transformer blok, trénink (AdamW, LR plán, mixed precision), generování, vizualizace attention | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phtepic/llm-kurz/blob/main/01_gpt_od_nuly.ipynb) |
| 2 | **Moderní LLM: celá pipeline v malém** *(cílový stav)* — český web (FineWeb-2), vlastní BPE tokenizer, architektura à la Llama/Qwen (RMSNorm, RoPE, GQA, QK-norm, SwiGLU, volitelně MoE), Muon + WSD, `torch.compile`, KV cache, top-p, SFT s chatovou šablonou, RL s ověřitelnou odměnou (GRPO) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phtepic/llm-kurz/blob/main/02_moderni_llm.ipynb) |

Lekce 2 je záměrně „napřed“: ukazuje, kam se kurz míří, a spoustu věcí jen použije. Další lekce je postupně rozeberou do hloubky.

**Vizuální průvodce k lekci 2:** [phtepic.github.io/llm-kurz/02_moderni_llm.html](https://phtepic.github.io/llm-kurz/02_moderni_llm.html) — diagramy, interaktivní grafy (BPE, RoPE, top-p, Newton–Schulz, WSD, GRPO) a matematika. English version: [Modern LLM in Miniature](https://phtepic.github.io/llm-kurz/en/02_modern_llm.html).

### Nástroje
[phtepic.github.io/llm-kurz/nastroje](https://phtepic.github.io/llm-kurz/nastroje/) (kód ve složce [`nastroje/`](nastroje/)):
- **[Hřiště s modelem](https://phtepic.github.io/llm-kurz/nastroje/hriste.html)** — natrénovaný model z lekce 2 běží přímo v prohlížeči (čistý JavaScript, bez serveru). Ukazuje kandidáty a pravděpodobnosti každého tokenu, entropii, attention a vliv nastavení vzorkování; porovná base/SFT/RL. Načte složku `hf_model/`, kterou vytvoří `export_gguf.py`.
- **[Kalkulačka tréninku](https://phtepic.github.io/llm-kurz/nastroje/kalkulacka.html)** — čas, paměť GPU, elektřina a cena tréninku nebo doladění (pretrain, LoRA, QLoRA, inference) na kartách od RTX 3060 po H100.

### Plánované doučovací lekce
- Tokenizace: BPE od nuly
- Efektivita tréninku: FLOPs, MFU, roofline, `torch.compile`, FlashAttention, distribuovaný trénink
- Architektura do hloubky: RoPE a prodlužování kontextu, normalizace, GQA/MLA, MoE
- Optimalizace: Adam vs. Muon, LR plány, škálovací zákony
- Post-training: SFT, LoRA, RLHF/PPO, DPO, GRPO
- Inference: KV cache, kvantizace, speculative decoding
- Evaluace a interpretabilita

## Jak spustit
1. Klikni na **Open in Colab** u lekce.
2. `Runtime → Change runtime type → T4 GPU` (stačí bezplatná verze Colabu).
3. Spouštěj buňky postupně (`Shift+Enter`).

Odkaz vždy otevře aktuální verzi z větve `main`. Vlastní úpravy si v Colabu ulož přes `File → Save a copy in Drive` nebo `Save a copy in GitHub`.

## Spuštění modelu z lekce 2 v LM Studiu
Architektura z lekce 2 je shodná s Qwen3, takže model jde převést do GGUF a pustit v LM Studiu (nebo Ollamě / llama.cpp). Stáhni z Colabu `rl.pt` a `tokenizer.json` (poslední buňka sekce 6), pak:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch transformers safetensors sentencepiece numpy
python export_gguf.py ~/Downloads/rl.pt ~/Downloads/tokenizer.json   # → llm-kurz.gguf (naklonuje si llama.cpp)
~/.lmstudio/bin/lms import llm-kurz.gguf --user-repo llm-kurz/moderni-llm
```

V LM Studiu pak model vyber a napiš např. *„Napiš text, ve kterém budou slova: kočka, zahrada, sluníčko“* — nic jiného model neumí. Kontext je jen 512 tokenů.

## Předpoklady
Python, základy lineární algebry, pravděpodobnosti a derivací. PyTorch se učí za pochodu.
