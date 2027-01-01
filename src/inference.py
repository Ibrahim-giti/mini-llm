import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from config import ModelArgs
from model import Transformer


class LLM:

    def __init__(self, model: Transformer, tokenizer: Tokenizer, stop_token):
        self.model = model
        self.tokenizer = tokenizer
        self.stop_token = stop_token

    @classmethod
    def from_folder(cls, folder: str):
        """load everything from a downloaded hugging face folder"""
        folder = Path(folder)

        weights = load_file(folder / "model.safetensors")
        weights = {name.removeprefix("model."): t for name, t in weights.items()}
        model = Transformer(ModelArgs.from_json(folder / "config.json"))
        model.load_state_dict(weights)

        tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))

        stop = json.loads((folder / "generation_config.json").read_text())["eos_token_id"]
        stop_tokens = set(stop) if isinstance(stop, list) else {stop}

        return cls(model.eval(), tokenizer, stop_tokens)



    def generate(self, prompt, max_new=50):
        ids = self.tokenizer.encode(prompt).ids
        for _ in range(max_new):
            with torch.no_grad():
                scores = self.model(torch.tensor([ids]))
            next_id = scores[0, -1].argmax().item()
            if next_id in self.stop_token:
                break
            ids.append(next_id)
        return self.tokenizer.decode(ids)


if __name__ == "__main__":

    llm = LLM.from_folder("../models/qwen3")
    print(llm.generate("The capital of France is"))