# Lyrics - TextCNN, hierarchical attention and whole-song transformer classifiers

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence



def masked_average(values, mask):
    """Average only the real positions in each row."""
    weights = mask.float() / mask.sum(1, keepdim=True).clamp(min=1)
    return (values * weights.unsqueeze(2)).sum(1)


class AttentionLayer(nn.Module):
    """A bidirectional GRU with the learned context vector from Tsaptsinos (2017)."""

    def __init__(self, width, use_attention):
        """Use 50 hidden units in each direction and 100 attention states."""
        super().__init__()
        self.gru = nn.GRU(width, 50, batch_first=True, bidirectional=True)
        self.score = nn.Sequential(nn.Linear(100, 100), nn.Tanh(),
                                   nn.Linear(100, 1, bias=False))
        self.use_attention = use_attention

    def forward(self, vectors, mask):
        """Exclude padded positions from both recurrence and attention."""
        lengths = mask.sum(1).cpu()
        packed = pack_padded_sequence(vectors, lengths, batch_first=True,
                                      enforce_sorted=False)
        hidden, _ = self.gru(packed)
        states, _ = pad_packed_sequence(hidden, batch_first=True,
                                        total_length=mask.shape[1])
        if not self.use_attention:
            return masked_average(states, mask)
        scores = self.score(states).squeeze(2).masked_fill(~mask, -torch.inf)
        weights = scores.softmax(dim=1)
        self.weights = weights.detach()
        return (states * weights.unsqueeze(2)).sum(1)


class HierarchicalAttention(nn.Module):
    """Encode words into lines, then lines into a song."""

    def __init__(self, size, dropout, attention=True):
        """Initialize separate word and line encoders."""
        super().__init__()
        self.embedding = nn.Embedding(size, 100, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        self.words = AttentionLayer(100, attention)
        self.lines = AttentionLayer(100, attention)
        self.width = 100

    def forward(self, ids, counts):
        """Run the word encoder once for every nonempty line."""
        valid = ids.ne(0).any(2)
        words = ids[valid]
        encoded = self.words(self.dropout(self.embedding(words)), words.ne(0))
        lines = encoded.new_zeros((*valid.shape, self.width))
        lines[valid] = encoded
        return self.lines(self.dropout(lines), valid)


class TextCNN(nn.Module):
    """Use filters spanning three, four and five words, then global max pooling."""

    def __init__(self, size, filters):
        """Build parallel convolutions on the same word embeddings."""
        super().__init__()
        self.embedding = nn.Embedding(size, 100, padding_idx=0)
        self.filters = nn.ModuleList()
        for width in (3, 4, 5):
            self.filters.append(nn.Conv1d(100, filters, width))
        self.width = filters * 3

    def forward(self, ids, counts):
        """Keep the strongest match for each filter, ignoring padding windows."""
        words = ids[:, 0]
        lengths = words.ne(0).sum(1, keepdim=True)
        vectors = self.embedding(words).transpose(1, 2)
        pooled = []
        for layer in self.filters:
            responses = layer(vectors).relu()
            positions = torch.arange(responses.shape[2], device=ids.device)
            valid = positions < (lengths - layer.kernel_size[0] + 1).clamp(min=1)
            pooled.append(responses.masked_fill(~valid.unsqueeze(1), 0).amax(2))
        return torch.cat(pooled, dim=1)


class SongTransformer(nn.Module):
    """Combine valid chunks before computing one classification loss per song."""

    def __init__(self, settings, pad):
        """Load the selected encoder and choose how to pool passages."""
        super().__init__()
        from transformers import AutoModel

        self.name = settings["model"]
        self.mode = settings["reading"]
        self.pad = pad
        checkpoint = settings["checkpoint"]
        try:
            self.encoder = AutoModel.from_pretrained(checkpoint, dtype=torch.float32,
                                                     local_files_only=True)
        except OSError:
            self.encoder = AutoModel.from_pretrained(checkpoint, dtype=torch.float32)
        self.width = self.encoder.config.hidden_size
        self.token_pool = settings["token_pool"]
        if self.name == "longformer":
            self.encoder.gradient_checkpointing_enable()
        if self.mode == "multihead":
            self.multiple = nn.MultiheadAttention(self.width, 4, batch_first=True)
        elif self.mode in ("attention", "line_attention", "distinct", "counts", "sections"):
            self.scorer = nn.Linear(self.width + int(self.mode == "counts"), 1)

    def encode(self, ids):
        """Use the first token or the mean of real tokens in each passage."""
        mask = ids.ne(self.pad)
        length = int(mask.sum(1).max())
        mask = mask[:, :length].long()
        arguments = {"input_ids": ids[:, :length].long(), "attention_mask": mask}
        if self.name == "longformer":
            global_mask = torch.zeros_like(mask)
            global_mask[:, 0] = 1
            arguments["global_attention_mask"] = global_mask
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
            outputs = self.encoder(**arguments)
        hidden = outputs.last_hidden_state.float()
        if self.token_pool == "mean":
            return masked_average(hidden, mask)
        return hidden[:, 0]

    def forward(self, ids, counts):
        """Skip padding chunks. Keep distinct-line counts available to attention."""
        valid = ids.ne(self.pad).any(2)
        encoded = self.encode(ids[valid])
        vectors = encoded.new_zeros((*valid.shape, self.width))
        vectors[valid] = encoded
        self.valid = valid
        if self.mode == "chunks":
            return vectors
        if self.mode == "multihead":
            pooled, weights = self.multiple(vectors[:, :1], vectors, vectors,
                                            key_padding_mask=~valid)
            self.weights = weights[:, 0].detach()
            return pooled[:, 0]
        if not hasattr(self, "scorer"):
            return masked_average(vectors, valid)
        features = vectors
        if self.mode == "counts":
            features = torch.cat([vectors, counts.unsqueeze(2)], dim=2)
        scores = self.scorer(features).squeeze(2).masked_fill(~valid, -torch.inf)
        weights = scores.softmax(dim=1)
        self.weights = weights.detach()
        return (vectors * weights.unsqueeze(2)).sum(1)


class GenreNetwork(nn.Module):
    """Add optional song statistics and score every genre."""

    def __init__(self, settings, reader, genres, numeric_width):
        """Choose the text model and its classification head."""
        super().__init__()
        vocabulary_size = len(reader.vocabulary) + 2
        if settings["model"] == "han":
            self.text = HierarchicalAttention(vocabulary_size, settings["dropout"],
                                              settings["attention"])
        elif settings["model"] == "textcnn":
            self.text = TextCNN(vocabulary_size, settings["filters"])
        else:
            self.text = SongTransformer(settings, reader.pad)
        self.objective = settings["objective"]
        self.dropout = nn.Dropout(settings["dropout"])
        width = self.text.width + numeric_width
        if self.objective == "anchor":
            self.projection = nn.Linear(width, 64)
            self.anchors = nn.Embedding(genres, 64)
        elif self.objective == "projection":
            self.head = nn.Sequential(nn.Linear(width, 64), nn.Linear(64, genres))
        else:
            self.head = nn.Linear(width, genres)

    def score(self, features):
        """Compare against genre reference points or use a linear layer."""
        features = self.dropout(features)
        if self.objective == "anchor":
            return -torch.cdist(self.projection(features), self.anchors.weight, p=1)
        return self.head(features)

    def one_pass(self, ids, counts, numbers):
        """Keep the old RoBERTa probability average as a control."""
        text = self.text(ids, counts)
        if text.ndim == 3:
            repeated = numbers.unsqueeze(1).expand(-1, text.shape[1], -1)
            features = torch.cat([text, repeated], dim=2)
            self.features = masked_average(features, self.text.valid).detach()
            probabilities = self.score(features).softmax(dim=2)
            return masked_average(probabilities, self.text.valid).clamp(min=1e-12).log()
        features = torch.cat([text, numbers], dim=1)
        self.features = features.detach()
        return self.score(features)

    def forward(self, ids, counts, numbers):
        """Use two stochastic passes only for dropout consistency training."""
        first = self.one_pass(ids, counts, numbers)
        if self.training and self.objective in ("rdrop", "two_pass"):
            second = self.one_pass(ids, counts, numbers)
            return torch.stack([first, second])
        return first


class GenreLoss(nn.Module):
    """Compare cross-entropy, focal loss, LDAM and dropout consistency."""

    def __init__(self, objective, counts):
        """Compute margins and weights using the original training counts."""
        super().__init__()
        self.objective = objective
        counts = counts.float()
        self.register_buffer("margin", 0.5 * (counts.min() / counts) ** 0.25)
        self.register_buffer("weights", (counts.mean() / counts).sqrt())

    def forward(self, scores, target):
        """Return the mean loss for this batch of songs."""
        if scores.ndim == 3:
            first, second = scores.log_softmax(2)
            loss = (F.nll_loss(first, target) + F.nll_loss(second, target)) / 2
            if self.objective == "rdrop":
                forward = F.kl_div(first, second.exp(), reduction="batchmean")
                reverse = F.kl_div(second, first.exp(), reduction="batchmean")
                loss = loss + (forward + reverse) / 2
            return loss
        if self.objective == "focal":
            loss = F.cross_entropy(scores, target, reduction="none")
            return ((1 - torch.exp(-loss)) * loss).mean()
        if self.objective == "ldam":
            scores = scores - F.one_hot(target, scores.shape[1]) * self.margin
        if self.objective == "weighted":
            return F.cross_entropy(scores, target, weight=self.weights)
        return F.cross_entropy(scores, target)
