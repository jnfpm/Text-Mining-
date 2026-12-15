# Lyrics - optional training-only experiments for word and transformer models

import time

import numpy as np
import torch
from scipy.sparse import coo_matrix
from tqdm import tqdm


def check_time(deadline):
    """Stop an expensive experiment at a batch boundary."""
    if time.monotonic() >= deadline:
        raise TimeoutError("Reached this experiment's time budget.")


def cooccurrences(ids, vocabulary_size):
    """Count nearby word pairs within lines, giving distant pairs less weight."""
    lines = ids.reshape(-1, ids.shape[-1])
    counts = None
    for distance in range(1, min(6, lines.shape[1])):
        left = lines[:, :-distance].ravel()
        right = lines[:, distance:].ravel()
        valid = (left > 1) & (right > 1)
        weight = np.full(valid.sum(), 1 / distance, dtype=np.float32)
        pairs = coo_matrix((weight, (left[valid], right[valid])),
                           shape=(vocabulary_size, vocabulary_size)).tocsr()
        if counts is None:
            counts = pairs
        else:
            counts = counts + pairs
    return (counts + counts.T).tocoo()


def initialize_glove(embedding, ids, device, writer, deadline):
    """Learn 100-dimensional GloVe vectors from this training split before HAN."""
    pairs = cooccurrences(ids, embedding.num_embeddings)
    if pairs.nnz == 0:
        return
    rows = torch.as_tensor(pairs.row, device=device)
    columns = torch.as_tensor(pairs.col, device=device)
    counts = torch.as_tensor(pairs.data, device=device)
    # Each vector has one extra coordinate for its word bias.
    words = torch.nn.Embedding(embedding.num_embeddings, 101, device=device)
    contexts = torch.nn.Embedding(embedding.num_embeddings, 101, device=device)
    torch.nn.init.uniform_(words.weight, -0.05, 0.05)
    torch.nn.init.uniform_(contexts.weight, -0.05, 0.05)
    optimizer = torch.optim.Adagrad([words.weight, contexts.weight], lr=0.05)
    for epoch in tqdm(range(5), desc="Learning GloVe vectors"):
        order = torch.randperm(len(counts), device=device)
        for batch in order.split(8192):
            check_time(deadline)
            left = words(rows[batch])
            right = contexts(columns[batch])
            dot = (left[:, :-1] * right[:, :-1]).sum(1)
            difference = dot + left[:, -1] + right[:, -1] - counts[batch].log()
            weight = (counts[batch] / 100).clamp(max=1) ** 0.75
            loss = (weight * difference.square()).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        writer.add_scalar("glove/loss", loss.item(), epoch)
    with torch.no_grad():
        embedding.weight.copy_(words.weight[:, :-1] + contexts.weight[:, :-1])
        embedding.weight[0].zero_()


def adapt_encoder(network, reader, ids, writer, deadline):
    """Mask 15% of training tokens, then copy the adapted encoder into the classifier."""
    from transformers import AutoModelForMaskedLM, DataCollatorForLanguageModeling

    from config import CHECKPOINTS

    device = next(network.parameters()).device
    model = AutoModelForMaskedLM.from_pretrained(CHECKPOINTS["roberta"],
                                                local_files_only=True).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    collate = DataCollatorForLanguageModeling(reader.tokenizer, mlm_probability=0.15)
    passages = ids.reshape(-1, ids.shape[-1])
    passages = passages[passages[:, 0] != reader.pad]
    for step, start in enumerate(tqdm(range(0, len(passages), 8), desc="Masked lyrics")):
        check_time(deadline)
        batch = collate([{"input_ids": row.tolist()} for row in passages[start:start + 8]])
        if (batch["labels"] != -100).any():
            optimizer.zero_grad()
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                result = model(input_ids=batch["input_ids"].to(device),
                               attention_mask=batch["attention_mask"].to(device),
                               labels=batch["labels"].to(device))
            result.loss.backward()
            optimizer.step()
            writer.add_scalar("adaptation/loss", result.loss.item(), step)
    network.text.encoder.load_state_dict(model.base_model.state_dict(), strict=False)


def mix_excerpts(inputs, targets, groups, reader, classes, seed):
    """Append 10% half-and-half examples from different training groups."""
    random = np.random.default_rng(seed)
    labels = classes[targets]
    sources = np.flatnonzero(np.isin(labels, ["rb", "country", "rock"]))
    pop = np.flatnonzero(labels == "pop")
    rap = np.flatnonzero(labels == "rap")
    wanted = len(labels) // 10
    pairs = []
    for _ in range(wanted * 5):
        if len(pairs) == wanted or not len(sources) or not len(pop):
            break
        first = random.choice(sources)
        others = pop
        if labels[first] == "rb" and len(rap) and random.random() < 0.5:
            others = rap
        second = random.choice(others)
        if groups[first] != groups[second]:
            pairs.append(random.permutation([first, second]))
    probabilities = np.eye(len(classes), dtype=np.float32)[targets]
    if not pairs:
        return inputs, probabilities
    mixed = np.full((len(pairs), reader.maximum, reader.length), reader.pad, dtype=np.int32)
    keep = []
    for row, pair in enumerate(pairs):
        excerpts = []
        for source in pair:
            tokens = inputs["ids"][source].ravel()
            tokens = tokens[tokens != reader.pad]
            if reader.tokenizer is not None:
                tokens = tokens[(tokens != reader.start) & (tokens != reader.end)]
            excerpts.append(tokens)
        width = min((reader.length - 3) // 2, len(excerpts[0]), len(excerpts[1]))
        if width < 3:
            continue
        left, right = excerpts[0][:width], excerpts[1][:width]
        if reader.tokenizer is not None:
            combined = np.r_[reader.start, left, reader.end, right, reader.end]
        else:
            combined = np.r_[left, 1, right]
        mixed[row, 0, :len(combined)] = combined
        keep.append(row)
    if keep:
        rows = np.array(pairs)[keep]
        inputs["ids"] = np.concatenate([inputs["ids"], mixed[keep]])
        for key in ("numbers", "counts"):
            values = inputs[key]
            inputs[key] = np.concatenate([values, values[rows].mean(axis=1)])
        probabilities = np.concatenate([probabilities, probabilities[rows].mean(axis=1)])
    return inputs, probabilities
