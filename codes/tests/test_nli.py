from types import SimpleNamespace

import numpy as np
import pytest

from nli import _label_columns, encode_pairs, nli_matrix


@pytest.mark.parametrize("id2label, columns", [
    ({0: "CONTRADICTION", 1: "NEUTRAL", 2: "ENTAILMENT"}, [0, 1, 2]),  # microsoft/deberta-large-mnli
    ({0: "entailment", 1: "neutral", 2: "contradiction"}, [2, 1, 0]),
    ({0: "contradiction", 1: "entailment", 2: "neutral"}, [0, 2, 1]),  # cross-encoder/nli-deberta-v3-*
])
def test_nli_outputs_are_reordered(id2label, columns):
    assert _label_columns(id2label) == columns


def test_two_class_nli_models_are_refused():
    with pytest.raises(ValueError):
        _label_columns({0: "entailment", 1: "not_entailment"})


class RecordingTokenizer:
    """Stands for a tokenizer: remembers the texts it is called with."""

    def __init__(self, sep_token):
        self.sep_token = sep_token

    def __call__(self, *texts, **kwargs):
        if kwargs.get("add_special_tokens") is False:  # token count of one text: one per word
            return SimpleNamespace(input_ids=texts[0].split())
        return texts

    def decode(self, ids):
        return " ".join(ids)


def test_bert_style_tokenizers_get_the_format_of_the_original_code():
    calls = encode_pairs(RecordingTokenizer("[SEP]"), ["Q? Paris"], ["Q? Lyon"])
    assert calls == (["Q? Paris [SEP] Q? Lyon"],)


def test_other_tokenizers_get_their_pair_format():
    calls = encode_pairs(RecordingTokenizer("</s>"), ["Q? Paris"], ["Q? Lyon"])
    assert calls == (["Q? Paris"], ["Q? Lyon"])


def test_long_texts_are_cut_so_that_both_stay_in_the_input():
    premise, hypothesis = "a " * 1000, "b " * 1000
    [text] = encode_pairs(RecordingTokenizer("[SEP]"), [premise], [hypothesis])[0]
    left, right = text.split(" [SEP] ")
    assert left.split() == ["a"] * 254 and right.split() == ["b"] * 254


class EchoNLI:
    """Stands for an NLIModel: the 'probabilities' encode which texts were compared."""

    def predict(self, premises, hypotheses):
        return np.array([[len(p), len(h), 0.0] for p, h in zip(premises, hypotheses)])


def test_nli_matrix_covers_every_ordered_pair():
    probs = nli_matrix(EchoNLI(), "Q?", ["a", "bbb"])
    assert probs.shape == (2, 2, 3)
    # entry [i, j]: premise = question + response i, hypothesis = question + response j
    np.testing.assert_array_equal(probs[..., 0], [[4, 4], [6, 6]])
    np.testing.assert_array_equal(probs[..., 1], [[4, 6], [4, 6]])


def test_long_outputs_can_be_read_from_their_end():
    class Recorder:
        tokenizer = RecordingTokenizer("[SEP]")

        def predict(self, premises, hypotheses):
            self.premises = premises
            return np.zeros((len(premises), 3))

    nli = Recorder()
    nli_matrix(nli, "Q?", ["w " * 1000 + "Paris", "Lyon"], keep="end")
    long_text, short_text = nli.premises[0], nli.premises[-1]
    assert long_text.split()[0] == "Q?" and long_text.split()[-1] == "Paris"  # question and answer kept
    assert len(long_text.split()) == 254 and short_text == "Q? Lyon"
