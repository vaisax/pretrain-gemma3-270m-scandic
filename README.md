# Gemma-3-270M architecture based LLM– Scandinavian Language pretraining

This project is about training **Gemma 3** (a Transformer-based language model) completely from scratch on **real Scandinavian text data**.  
We’re talking Norwegian, Danish, Swedish – the whole Nordic trio – using datasets like **mC4, Wikipedia, ScandiQA, Swedish Reviews, Nordic Pile**, and a few more for good measure.

The goal: a **production-ready** Scandinavian LLM that can handle long context lengths, big vocabularies, and solid efficiency optimizations (sliding window attention, grouped query attention, etc.).

---

## What’s Inside?

- A full **Transformer model implementation** (Gemma 3 style, medium size by default).
- Scandinavian-specific **tokenizer training** (BPE with special tokens).
- Dataset loader that can stream **huge corpora** without blowing up your RAM.
- Training loop with all the good stuff:
  - gradient accumulation  
  - mixed precision  
  - cosine learning rate schedule  
  - checkpointing (atomic saves)  
  - PyTorch 2.0 compilation  
- Text generation utilities to quickly test your trained model.

---

## Requirements

You’ll need a machine with either a GPU (CUDA or Apple MPS) or a lot of patience on CPU.  
Dependencies are mostly standard deep learning + Hugging Face tooling:

```
torch >= 2.0
datasets
tokenizers
tqdm
numpy
```

---

## How to Run

1. Clone this repo.  
2. Install the dependencies (ideally in a venv).  
3. Run training with:

   ```bash
   python3 train_scandi_gemma3.py
   ```

   It will automatically:
   - set up a tokenizer (saved as `scandinavian_tokenizer.json` if not found)  
   - load Scandinavian datasets (streaming mode)  
   - start training with checkpointing every 5000 steps  

4. If you already have checkpoints in the folder, it will pick up the latest one and resume training.

---

## Quick Start with Smaller Config

If you just want to test the pipeline on a laptop/CPU, edit the config in `train_scandi_gemma3.py`:

```python
GEMMA3_SCANDINAVIAN_CONFIG = {
    "vocab_size": 8000,         # smaller vocab
    "hidden_size": 256,         # smaller embedding dim
    "intermediate_size": 1024,  # smaller MLP
    "num_hidden_layers": 4,     # fewer layers
    "num_attention_heads": 4,   # fewer heads
    "max_position_embeddings": 512,
}
```

Then run training for a few steps to verify everything works:

```bash
python3 train_scandi_gemma3.py --max_steps 200
```

This won’t produce a useful model, but it’s a quick way to check the setup.

---

## Generating Text

After training, you can generate text with something like:

```python
from tokenizers import Tokenizer
import torch

# Load tokenizer and model
tokenizer = Tokenizer.from_file("scandinavian_tokenizer.json")
checkpoint = torch.load("final_scandinavian_gemma3.pt", map_location="cpu")

# You’ll need the Gemma3Model class (already in this repo)
model = Gemma3Model(checkpoint['config'])
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

prompt = "Sverige är ett vackert"
generated = generate_text(model, tokenizer, prompt, max_length=100, temperature=0.7)
print(generated)
```

---

## Model Config (Default)

- **Context length**: 4096  
- **Embedding dim**: 1024  
- **Heads**: 16  
- **Layers**: 24  
- **Total params**: ~1B (depending on vocab size)  
- **Attention**: sliding + full mix  

---

## Notes

- This is not a toy model – full training will require **serious compute** (multi-GPU or TPU preferred).  
- You can adjust config in `GEMMA3_SCANDINAVIAN_CONFIG` and `TRAINING_CONFIG`.  
- By default, training is mixed precision with gradient accumulation for effective batch sizes.  
- Text generation is included for quick sanity checks.

---

## License

```
Apache License 2.0
```
