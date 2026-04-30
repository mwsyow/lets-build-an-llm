import torch


def format_input(input_data: dict) -> str:
    output = "Below is an instruction that describes a task. Write a response that appropriately completes the request."
    output += "\n\n### Instruction:\n" + input_data["instruction"]
    output += (
        ("\n\n" + "### Input:\n" + input_data["input"] + "\n")
        if input_data["input"].strip()
        else ""
    )
    output = output.strip()
    return output


def partition_data(data, train_frac, val_frac):
    train_end = int(len(data) * train_frac)
    val_end = train_end + int(len(data) * val_frac)

    train_data = data[:train_end]
    val_data = data[train_end:val_end]
    test_data = data[val_end:]

    return train_data, val_data, test_data


def collate_fn(
    batch_data, device, pad_token_id=50256, ignore_index=-100, allowed_max_len=None
):
    max_len = max([len(d) + 1 for d in batch_data])

    X, y = [], []
    pad = [pad_token_id]
    for batch in batch_data:
        padded_entry = batch + pad * (max_len - len(batch))
        train = torch.tensor(padded_entry[:-1])
        target = torch.tensor(padded_entry[1:])

        # mask extra padding in the target to ignore losses corresponding to this prediction
        # don't include the first padding since it helps the model to learn how to stop generating tokens
        mask = target == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            target[indices[1:]] = ignore_index

        if allowed_max_len is not None:
            train = train[:allowed_max_len]
            target = target[:allowed_max_len]

        X.append(train)
        y.append(target)

    X = torch.stack(X, dim=0)
    y = torch.stack(y, dim=0)
    return X.to(device), y.to(device)
