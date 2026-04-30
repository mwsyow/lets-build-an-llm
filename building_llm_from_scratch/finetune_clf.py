import os
import time

import tiktoken
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from building_llm_from_scratch.dataset import SpamDataset
from building_llm_from_scratch.gpt_download import download_and_load_gpt2
from building_llm_from_scratch.my_gpt import GPTModel, ModelType, cfg_builder, load_weights_into_gpt

tokenizer = tiktoken.get_encoding("gpt2")
device = torch.device("mps" if torch.mps.is_available() else "cpu")
device = torch.device("cpu")

BASE_MODEL_PATH = "clf_model.pth"


def calc_accuracy_loader(
    dataloader: DataLoader, model: GPTModel, device: str, num_batches: int = None
):
    model.eval()
    if len(dataloader) == 0:
        return float("nan")
    if num_batches is None or len(dataloader) < num_batches:
        num_batches = len(dataloader)

    correct_predictions, num_examples = 0, 0
    for i, (input_batch, target_batch) in enumerate(dataloader):
        if i >= num_batches:
            break
        input_batch = input_batch.to(device)  # (batch_size, n_tokens)
        target_batch = target_batch.to(device)  # (batch_size)

        with torch.no_grad():
            logits = model(
                input_batch
            )[
                :, -1, :
            ]  # outputs -> (batch_size, num_classes); only extract logits corresponding of last input tokens for each batch
        preds = torch.argmax(
            logits, dim=-1
        )  # preds -> (batch_size); argmax spits out the index in which the logit is the highest which corresponds to the class the model predicts the input text belongs to
        num_examples += preds.shape[0]
        correct_predictions += (
            (preds == target_batch).sum().item()
        )  # calculate correct predictions across batch
    return correct_predictions / num_examples  # calculate accuracy


def calc_loss_batch(input_batch, target_batch, model, device):
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)
    logits = model(
        input_batch
    )[
        :, -1, :
    ]  # as mentioned above, we only need the logits corresponding to the last input tokens for each batch to calculate the loss in classification
    loss = F.cross_entropy(logits, target_batch)
    return loss


def calc_loss_loader(dataloader, model, device, num_batches=None):
    if len(dataloader) == 0:
        return float("nan")
    if num_batches is None or len(dataloader) < num_batches:
        num_batches = len(dataloader)

    total_loss = 0
    for i, (input_batch, target_batch) in enumerate(dataloader):
        if i >= num_batches:
            break
        batch_loss = calc_loss_batch(input_batch, target_batch, model, device)
        total_loss += batch_loss.item()
    return total_loss / num_batches


def evaluate_model(model, train_dataloader, val_dataloader, device, eval_iter):
    model.eval()
    with torch.no_grad():
        train_loss = calc_loss_loader(train_dataloader, model, device, eval_iter)
        val_loss = calc_loss_loader(val_dataloader, model, device, eval_iter)
    model.train()
    return train_loss, val_loss


def train_classifier_simple(
    model,
    train_dataloader,
    val_dataloader,
    optimizer,
    device,
    num_epochs,
    eval_freq,
    eval_iter,
):
    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    global_step, num_example_seen = -1, 0
    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_dataloader:
            model.zero_grad()
            loss = calc_loss_batch(input_batch, target_batch, model, device)
            loss.backward()
            optimizer.step()

            num_example_seen += len(target_batch)
            global_step += 1

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_dataloader, val_dataloader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                print(
                    f"Ep {epoch + 1} (Step {global_step:06d}): "
                    f"Train loss {train_loss:.3f}, "
                    f"Val loss {val_loss:.3f}"
                )

        train_acc = calc_accuracy_loader(train_dataloader, model, device, eval_iter)
        val_acc = calc_accuracy_loader(val_dataloader, model, device, eval_iter)
        print(f"Training accuracy: {train_acc * 100:.2f}% | ", end="")
        print(f"Validation accuracy: {val_acc * 100:.2f}%")
        train_accs.append(train_acc)
        val_accs.append(val_acc)
    return train_losses, val_losses, train_accs, val_accs, num_example_seen


def create_dataloader(batch_size, num_workers, context_length):
    train_dataset = SpamDataset("train.csv", tokenizer, context_length)
    val_dataset = SpamDataset("val.csv", tokenizer, context_length)
    test_dataset = SpamDataset("test.csv", tokenizer, context_length)

    train_dataloader = DataLoader(
        train_dataset,
        batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size,
        num_workers=num_workers,
        drop_last=False,
    )
    test_dataloader = DataLoader(
        test_dataset,
        batch_size,
        num_workers=num_workers,
        drop_last=False,
    )
    return train_dataloader, val_dataloader, test_dataloader


def train_gpt_clf(
    train_dataloader, val_dataloader, cfg, num_classes, num_epochs, save_path
):
    _, params = download_and_load_gpt2("124M", "gpt2")

    gpt = GPTModel(**cfg)

    for param in gpt.parameters():
        param.requires_grad = False

    load_weights_into_gpt(gpt, params)

    gpt.out_head = nn.Linear(cfg["emb_dim"], num_classes)

    for param in gpt.final_layernorm.parameters():
        param.requires_grad = True
    for param in gpt.trf_blocks[-1].parameters():
        param.requires_grad = True

    gpt.to(device)

    start_time = time.time()
    optimizer = torch.optim.AdamW(gpt.parameters(), lr=5e-5, weight_decay=0.1)
    train_losses, val_losses, train_accs, val_accs, examples_seen = (
        train_classifier_simple(
            gpt,
            train_dataloader,
            val_dataloader,
            optimizer,
            device,
            num_epochs=num_epochs,
            eval_freq=50,
            eval_iter=5,
        )
    )
    end_time = time.time()
    execution_time_minutes = (end_time - start_time) / 60
    print(f"Training completed in {execution_time_minutes:.2f} minutes.")

    torch.save(gpt.state_dict(), save_path)


def accuracy_gpt_base():
    num_classes = 2
    num_workers = 0
    batch_size = 8
    num_epochs = 5

    cfg = cfg_builder(ModelType.SMALL)

    train_dataloader, val_dataloader, test_dataloader = create_dataloader(
        batch_size, num_workers, 256
    )

    if not os.path.exists(BASE_MODEL_PATH):
        train_gpt_clf(
            train_dataloader,
            val_dataloader,
            cfg,
            num_classes,
            num_epochs,
            BASE_MODEL_PATH,
        )

    linear_layer = nn.Linear(cfg["emb_dim"], num_classes)

    model_state_dict = torch.load(BASE_MODEL_PATH)

    gpt = GPTModel(**cfg)
    gpt.out_head = linear_layer
    gpt.load_state_dict(model_state_dict)
    gpt.to(device)
    test_accuracy_base = calc_accuracy_loader(test_dataloader, gpt, device)
    print(f"Accuracy GPT w/ ctx lenth 256: {test_accuracy_base:.2f}%")
    return test_accuracy_base


def exc_6_1():
    # ========================================================================
    # ========================================================================
    # NOTE Training gpt with context length of 1024 need more Memory (OOM)
    # ========================================================================
    # ========================================================================

    num_classes = 2
    num_workers = 0
    batch_size = 8

    cfg = cfg_builder(ModelType.SMALL)

    _, _, test_dataloader = create_dataloader(batch_size, num_workers, 256)

    train_dataloader_exc_6_1, val_dataloader_exc_6_1, test_dataloader_exc_6_1 = (
        create_dataloader(batch_size, num_workers, cfg["context_length"])
    )

    if not os.path.exists("exc_6_1_model.pth"):
        train_gpt_clf(
            train_dataloader_exc_6_1,
            val_dataloader_exc_6_1,
            cfg,
            num_classes,
            5,
            "exc_6_1_model.pth",
        )

    linear_layer = nn.Linear(cfg["emb_dim"], num_classes)

    model_state_dict = torch.load("clf_model.pth")
    model_state_dict_exc_6_1 = torch.load("exc_6_1_model.pth")

    gpt_base = GPTModel(**cfg)
    gpt_exc_6_1 = GPTModel(**cfg)

    gpt_base.out_head = linear_layer
    gpt_exc_6_1.out_head = linear_layer

    gpt_base.load_state_dict(model_state_dict)
    gpt_exc_6_1.load_state_dict(model_state_dict_exc_6_1)
    # gpt_exc_6_1.load_state_dict(model_state_dict)

    gpt_base.to(device)
    gpt_exc_6_1.to(device)

    test_accuracy_base = calc_accuracy_loader(test_dataloader, gpt_base, device)
    test_accuracy_exc_6_1 = calc_accuracy_loader(
        test_dataloader_exc_6_1, gpt_exc_6_1, device
    )
    print(f"Accuracy GPT w/ ctx length 256: {test_accuracy_base:.2f}%")
    print(f"Accuracy GPT w/ ctx length 1024: {test_accuracy_exc_6_1:.2f}%")


def train_gpt_exc_6_2(
    train_dataloader, val_dataloader, cfg, num_classes, num_epochs, save_path
):
    _, params = download_and_load_gpt2("124M", "gpt2")

    gpt = GPTModel(**cfg)

    load_weights_into_gpt(gpt, params)

    gpt.out_head = nn.Linear(cfg["emb_dim"], num_classes)

    gpt.to(device)

    start_time = time.time()
    optimizer = torch.optim.AdamW(gpt.parameters(), lr=5e-5, weight_decay=0.1)
    train_losses, val_losses, train_accs, val_accs, examples_seen = (
        train_classifier_simple(
            gpt,
            train_dataloader,
            val_dataloader,
            optimizer,
            device,
            num_epochs=num_epochs,
            eval_freq=50,
            eval_iter=5,
        )
    )
    end_time = time.time()
    execution_time_minutes = (end_time - start_time) / 60
    print(f"Training completed in {execution_time_minutes:.2f} minutes.")

    torch.save(gpt.state_dict(), save_path)


def exc_6_2():
    num_classes = 2
    num_workers = 0
    batch_size = 8
    num_epochs = 5
    save_path = "gpt_exc_6_2_model.pth"

    cfg = cfg_builder(ModelType.SMALL)

    train_dataloader, val_dataloader, test_dataloader = create_dataloader(
        batch_size, num_workers, 256
    )

    if not os.path.exists(save_path):
        train_gpt_exc_6_2(
            train_dataloader,
            val_dataloader,
            cfg,
            num_classes,
            num_epochs,
            save_path,
        )

    linear_layer = nn.Linear(cfg["emb_dim"], num_classes)

    model_state_dict = torch.load(save_path)

    gpt = GPTModel(**cfg)
    gpt.out_head = linear_layer
    gpt.load_state_dict(model_state_dict)
    gpt.to(device)
    test_accuracy_base = calc_accuracy_loader(test_dataloader, gpt, device)
    print(f"Accuracy GPT all layer finetuned: {test_accuracy_base:.2f}%")
    return test_accuracy_base


if __name__ == "__main__":
    exc_6_1()
