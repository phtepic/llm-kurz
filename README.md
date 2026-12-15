# LLM kurz — jak fungují velké jazykové modely, od nuly

Série Jupyter notebooků pro Google Colab, ve kterých stavíme jazykové modely vlastníma rukama — bez černých skříněk, s odvozením matematiky a komentáři v češtině.

## Lekce

| # | Téma | Otevřít |
|---|---|---|
| 1 | **Vlastní GPT od nuly** — tokenizace po znacích, self-attention, Transformer blok, trénink (AdamW, LR plán, mixed precision), generování, vizualizace attention | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/phtepic/llm-kurz/blob/main/01_gpt_od_nuly.ipynb) |

### Plánované lekce
2. Tokenizace: BPE od nuly
3. Reprodukce GPT-2 124M, efektivita tréninku (FLOPs, MFU, `torch.compile`)
4. Moderní architektura: RoPE, RMSNorm, SwiGLU, GQA
5. Post-training: SFT, LoRA, RLHF / DPO
6. Inference: KV cache, kvantizace, speculative decoding
7. Evaluace, škálovací zákony, interpretabilita

## Jak spustit
1. Klikni na **Open in Colab** u lekce.
2. `Runtime → Change runtime type → T4 GPU` (stačí bezplatná verze Colabu).
3. Spouštěj buňky postupně (`Shift+Enter`).

Odkaz vždy otevře aktuální verzi z větve `main`. Vlastní úpravy si v Colabu ulož přes `File → Save a copy in Drive` nebo `Save a copy in GitHub`.

## Předpoklady
Python, základy lineární algebry, pravděpodobnosti a derivací. PyTorch se učí za pochodu.
