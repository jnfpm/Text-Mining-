# Song reader - turns cleaned lyrics into the token ids a transformer reads
#
# A transformer reads at most a few hundred tokens at once, but many songs are longer.
# Three ways of reading a song are compared:
#   head_tail - one passage: the first quarter and the last three quarters of the budget
#   chunks    - up to 4 passages one after the other, each scored on its own
#   overlap   - up to 4 overlapping windows (each starts 3/4 of a window after the last)

import numpy as np
from tqdm import tqdm
from transformers import AutoTokenizer


def keep_head_and_tail(ids, budget):
    """keep the first quarter of the budget from the start and the rest from the end."""
    if len(ids) <= budget:
        return ids
    head_size = budget // 4
    tail_size = budget - head_size
    return ids[:head_size] + ids[-tail_size:]


def split_into_chunks(ids, budget, max_pieces):
    """cut the tokens into pieces of `budget` tokens, at most max_pieces pieces."""
    pieces = []
    for start in range(0, len(ids), budget):
        pieces.append(ids[start:start + budget])
        if len(pieces) == max_pieces:
            break
    if len(pieces) == 0:
        pieces.append([])     # empty lyrics still get one (empty) piece
    return pieces


def split_into_windows(ids, budget, max_pieces):
    """cut the tokens into overlapping windows: each one starts 3/4 of a window later."""
    step = budget * 3 // 4
    pieces = []
    start = 0
    while True:
        pieces.append(ids[start:start + budget])
        if start + budget >= len(ids) or len(pieces) == max_pieces:
            break
        start = start + step
    return pieces


class SongReader:
    """loads the tokenizer of a checkpoint and builds the passages of every song."""

    def __init__(self, settings):
        """load the tokenizer of the checkpoint and remember how to cut the songs."""
        self.reading = settings["reading"]
        self.length = settings["length"]
        self.max_pieces = settings["pieces"]
        self.tokenizer = AutoTokenizer.from_pretrained(settings["checkpoint"])
        self.pad = self.tokenizer.pad_token_id

        # The special tokens the checkpoint puts at the start and end of a passage
        special_ids = self.tokenizer("")["input_ids"]
        self.start = special_ids[0]
        self.end = special_ids[-1]

    def make_pieces(self, text):
        """return the list of passages (lists of token ids) of one song."""
        ids = self.tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"]
        budget = self.length - 2      # two places are needed for the start and end tokens
        if self.reading == "head_tail":
            pieces = [keep_head_and_tail(ids, budget)]
        elif self.reading == "chunks":
            pieces = split_into_chunks(ids, budget, self.max_pieces)
        else:
            pieces = split_into_windows(ids, budget, self.max_pieces)

        passages = []
        for piece in pieces:
            passages.append([self.start] + piece + [self.end])
        return passages

    def transform(self, texts):
        """return an array of token ids with shape (songs, pieces, length), padded."""
        ids = np.full((len(texts), self.max_pieces, self.length), self.pad, dtype=np.int32)
        for row, text in enumerate(tqdm(texts, desc="Tokenizing", disable=len(texts) < 2000)):
            passages = self.make_pieces(text)
            for column, passage in enumerate(passages):
                ids[row, column, :len(passage)] = passage
        return ids
