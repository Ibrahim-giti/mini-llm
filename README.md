# mini-llm

A minimal LLM inference engine in PyTorch. It loads the raw weights of an open-weight model and generates text, with the architecture written from scratch.

I built it to understand what happens between downloading a weight file and getting text out.

```text
$ python src/inference.py
The capital of France is Paris. The capital of Italy is Rome. The capital of Spain is Madrid. ...
```

**Supported model:** Qwen3 0.6B, runs with fine with cpu although slower obviously

## Get started

You need Python 3.10 or later and about 4 GB of free memory.

```bash
git clone https://github.com/Ibrahim-giti/mini-llm.git
cd mini-llm
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Download the model from hugging face (about 1.5 GB, no account needed):

```bash
pip install huggingface_hub
hf download Qwen/Qwen3-0.6B --local-dir models/qwen3
```

Generate text:

```bash
python src/inference.py
```

Or use it from your own code in `src/`:

```python
from inference import LLM

llm = LLM.from_folder("models/qwen3")
print(llm.generate("The capital of France is", max_new=50))
```


## Code

| File | What it does |
|---|---|
| `src/config.py` | Reads the model's sizes from `config.json` |
| `src/model.py` | RMSNorm, SwiGLU, RoPE, grouped-query attention and the Transformer |
| `src/inference.py` | Loads the weights and generates text |
| `src/test_*.py` | Tests |


## Acknowledgements

- [Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B) by the Qwen team
- Umar Jamil's video on coding Llama 2 from scratch, which is where I started