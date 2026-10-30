from types import SimpleNamespace

import torch

from embeddings.embedder import TransformerSentenceEncoder


class FakeTokenizer:
    """Tokenizer stub that records every content-token window passed to the model."""

    def __init__(self):
        self.prepared_content_windows = []
        self.tokenize_calls = []

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def tokenize(self, text):
        self.tokenize_calls.append(str(text))
        return str(text).split()

    def convert_tokens_to_ids(self, tokens):
        ids = []
        for index, token in enumerate(tokens, start=1):
            if token == "IMPORTANT_IDENTIFIER":
                ids.append(9999)
            elif token.startswith("token") and token[5:].isdigit():
                ids.append(int(token[5:]) + 1)
            else:
                ids.append(index)
        return ids

    def build_inputs_with_special_tokens(self, token_ids):
        content_ids = list(token_ids)
        self.prepared_content_windows.append(content_ids)
        return [101] + content_ids + [102]

    def pad(self, features, padding=True, return_tensors="pt"):
        max_length = max(len(item["input_ids"]) for item in features)
        input_rows = []
        mask_rows = []
        for item in features:
            pad_count = max_length - len(item["input_ids"])
            input_rows.append(item["input_ids"] + [0] * pad_count)
            mask_rows.append(item["attention_mask"] + [0] * pad_count)
        return {
            "input_ids": torch.tensor(input_rows, dtype=torch.long),
            "attention_mask": torch.tensor(mask_rows, dtype=torch.long),
        }


class FakeModel:
    def __call__(self, input_ids, attention_mask):
        values = input_ids.float()
        hidden = torch.stack((values, torch.ones_like(values)), dim=-1)
        return SimpleNamespace(last_hidden_state=hidden)


def make_encoder(max_seq_length=256, overlap=32):
    encoder = TransformerSentenceEncoder.__new__(TransformerSentenceEncoder)
    encoder.tokenizer = FakeTokenizer()
    encoder.transformer = FakeModel()
    encoder.device = torch.device("cpu")
    encoder.max_seq_length = max_seq_length
    encoder.chunk_overlap = overlap
    encoder.content_window_size = max_seq_length - 2
    encoder.dimension = 2
    return encoder


def test_identifier_after_token_256_is_encoded_in_a_later_window():
    encoder = make_encoder()
    text = " ".join(
        [f"token{index}" for index in range(300)] + ["IMPORTANT_IDENTIFIER"]
    )

    result = encoder.encode(text, batch_size=8, normalize_embeddings=False)

    assert result.shape == (1, 2), "One input must still produce one embedding."
    assert encoder.tokenizer.tokenize_calls == [text]
    assert len(encoder.tokenizer.prepared_content_windows) >= 2
    assert any(
        9999 in window
        for window in encoder.tokenizer.prepared_content_windows
    ), "The identifier beyond token 256 must be included in an encoded window."
    assert all(
        len(window) <= encoder.content_window_size
        for window in encoder.tokenizer.prepared_content_windows
    )


def test_windows_overlap_and_cover_every_token_without_double_weighting_overlap():
    encoder = make_encoder()
    token_ids = list(range(1, 701))

    windows = encoder._split_token_ids(token_ids)
    window_ids = [window for window, _ in windows]
    weights = [weight for _, weight in windows]

    assert len(window_ids) > 1
    assert all(0 < len(window) <= encoder.content_window_size for window in window_ids)
    assert set().union(*(set(window) for window in window_ids)) == set(token_ids)
    assert len(set(window_ids[0]).intersection(window_ids[1])) == encoder.chunk_overlap
    assert sum(weights) == len(token_ids)


def test_short_input_uses_one_window():
    encoder = make_encoder()
    assert encoder._split_token_ids([1, 2, 3, 4]) == [([1, 2, 3, 4], 4)]


class FakeLegacyBertTokenizer(FakeTokenizer):
    """Mimic a BertTokenizer that exposes CLS/SEP IDs but lacks the helper API."""

    cls_token_id = 101
    sep_token_id = 102

    def __getattribute__(self, name):
        if name == "build_inputs_with_special_tokens":
            raise AttributeError("build_inputs_with_special_tokens is unavailable")
        return super().__getattribute__(name)


def test_legacy_tokenizer_without_build_helper_uses_cls_and_sep_ids():
    encoder = make_encoder()
    encoder.tokenizer = FakeLegacyBertTokenizer()

    prepared = encoder._add_special_tokens([11, 22, 33])

    assert prepared == [101, 11, 22, 33, 102]
