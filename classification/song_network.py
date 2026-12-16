# Song network - a pretrained transformer that reads every passage of a song and scores six genres

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoModel, AutoConfig


def masked_average(values, mask):
    """average the rows of `values` where mask is true (padding is left out)."""
    weights = mask.float() / mask.sum(1, keepdim=True).clamp(min=1)
    return (values * weights.unsqueeze(2)).sum(1)


class SongTransformer(nn.Module):
    """encode each passage with the transformer and give one vector per passage."""

    def __init__(self, settings, pad):
        """load the pretrained encoder of the checkpoint."""
        super().__init__()
        if settings.get("local_weights"):
            config = AutoConfig.from_pretrained(settings["checkpoint"])
            self.encoder = AutoModel.from_config(config)
        else:
            self.encoder = AutoModel.from_pretrained(settings["checkpoint"], dtype=torch.float32)
        self.width = self.encoder.config.hidden_size
        self.token_pool = settings["token_pool"]
        self.pad = pad

    def encode(self, ids):
        """return one vector per passage: the first token ("cls") or the mean of the tokens."""
        mask = ids.ne(self.pad)
        # Cut the padding that no passage of this batch uses, to save GPU time
        longest = int(mask.sum(1).max())
        ids = ids[:, :longest].long()
        mask = mask[:, :longest].long()
        # bfloat16 on the GPU halves the memory and keeps the training stable
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda and torch.cuda.is_bf16_supported()):
            outputs = self.encoder(input_ids=ids, attention_mask=mask)
        hidden = outputs.last_hidden_state.float()
        if self.token_pool == "mean":
            return masked_average(hidden, mask)
        return hidden[:, 0]

    def forward(self, ids):
        """ids has shape (songs, pieces, length). returns (songs, pieces, width) and the real-piece mask."""
        is_real_piece = ids.ne(self.pad).any(2)
        encoded = self.encode(ids[is_real_piece])
        vectors = encoded.new_zeros((ids.shape[0], ids.shape[1], self.width))
        vectors[is_real_piece] = encoded
        return vectors, is_real_piece


class GenreNetwork(nn.Module):
    """transformer + dropout + one linear layer that scores the six genres."""

    def __init__(self, settings, pad, number_of_genres):
        """the encoder, a dropout layer and one linear layer for the six genres."""
        super().__init__()
        self.text = SongTransformer(settings, pad)
        self.reading = settings["reading"]
        self.dropout = nn.Dropout(settings["dropout"])
        self.head = nn.Linear(self.text.width, number_of_genres)

    def forward(self, ids):
        """return the log-probabilities of every genre, shape (songs, genres)."""
        vectors, is_real_piece = self.text(ids)
        # The song vector is kept for the UMAP map of the explanations
        self.song_vectors = masked_average(vectors, is_real_piece).detach()

        if self.reading == "chunks":
            # Each passage votes with its own probabilities, then the votes are averaged
            probabilities = self.head(self.dropout(vectors)).softmax(dim=2)
            song_probabilities = masked_average(probabilities, is_real_piece)
            return song_probabilities.clamp(min=1e-12).log()

        # overlap and head_tail: average the passage vectors first, then score once
        song_vector = masked_average(vectors, is_real_piece)
        scores = self.head(self.dropout(song_vector))
        return F.log_softmax(scores, dim=1)


def genre_weights(train_labels, number_of_genres):
    """weights sqrt(mean count / count): rb and country count more, pop counts less."""
    counts = torch.bincount(torch.as_tensor(train_labels), minlength=number_of_genres).float()
    return (counts.mean() / counts.clamp_min(1)).sqrt()
