import pandas as pd
import torch
from torch.utils.data import Dataset

from building_llm_from_scratch.finetune_instruction import format_input


class GPTDatasetV1(Dataset):
    def __init__(self, input_text: str, context_length: int, stride: int, tokenizer):
        self.token_ids = tokenizer.encode(input_text)
        self.context_length = context_length
        self.stride = stride
        self.X = []
        self.Y = []
        for i in range(0, len(self.token_ids) - self.context_length, self.stride):
            self.X.append(self.token_ids[i : i + self.context_length])
            self.Y.append(self.token_ids[i + 1 : i + self.context_length + 1])

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.tensor(self.X[idx]), torch.tensor(self.Y[idx])


class SpamDataset(Dataset):
    def __init__(
        self,
        csv_file: str,
        tokenizer,
        max_length: int = None,
        pad_token_id: str = 50256,
    ):
        df = pd.read_csv(csv_file)

        token_ids = tokenizer.encode_batch(df["Text"])
        if max_length is None:
            max_length = max([len(enc) for enc in token_ids])
        self.max_length = max_length
        self.X = [
            token + [pad_token_id] * (max_length - len(token)) for token in token_ids
        ]
        self.y = df["Label"]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return torch.tensor(self.X[idx]), torch.tensor(self.y[idx])


class InstructionDataset(Dataset):
    def __init__(self, data: list[dict], tokenizer):
        self.formatted_data = []
        for entry in data:
            prompt = format_input(entry)
            prompt += "\n\n###Response:\n" + entry["output"]
            self.formatted_data.append(tokenizer.encode(prompt))

    def __len__(self):
        return len(self.formatted_data)

    def __getitem__(self, idx):
        return self.formatted_data[idx]
