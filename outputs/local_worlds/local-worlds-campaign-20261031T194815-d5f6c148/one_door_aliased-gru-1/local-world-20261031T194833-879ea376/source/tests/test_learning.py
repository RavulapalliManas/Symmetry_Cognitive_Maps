import hashlib
import json
import shutil

import numpy as np
import pytest

from maclab.learning import retokenize


def test_prepare_cli_passes_requested_vocabulary(monkeypatch, tmp_path):
    from maclab import learning

    seen = []

    def prepare(destination, vocab):
        seen.append((destination, vocab))
        return {"vocab": vocab}

    monkeypatch.setattr(learning, "prepare", prepare)
    monkeypatch.setattr(
        "sys.argv",
        ["learning", "--prepare", "--data-dir", str(tmp_path), "--vocab", "32768"],
    )
    learning.main()
    assert seen == [(str(tmp_path), 32768)]


def corpus(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    manifest = {"source": "fixture", "files": {}}
    for split, text in [
        ("train", "apple banana apple <unk>\n"),
        ("valid", "unseen apple\n"),
    ]:
        content = text.encode()
        (source / f"{split}.txt").write_bytes(content)
        manifest["files"][split] = {
            "url": f"fixture:{split}",
            "sha256": hashlib.sha256(content).hexdigest(),
        }
    (source / "manifest.json").write_text(json.dumps(manifest))
    return source


def test_retokenization_is_train_only_pinned_and_reusable(tmp_path):
    source, destination = corpus(tmp_path), tmp_path / "tokens"
    manifest = retokenize(source, destination, vocab=4)
    vocab = json.loads((destination / "vocabulary.json").read_text())
    assert "unseen" not in vocab and "<unk>" not in vocab
    assert np.load(destination / "valid.npy")[0] == 0
    train = np.load(destination / "train.npy")
    assert train.dtype == np.int32 and train.max() < 4
    assert (
        hashlib.sha256(train.tobytes()).hexdigest()
        == manifest["files"]["train"]["token_sha256"]
    )
    assert retokenize(source, destination, vocab=4) == manifest
    train[0] = 0
    np.save(destination / "train.npy", train)
    with pytest.raises(ValueError, match="token IDs changed"):
        retokenize(source, destination, vocab=4)


def test_retokenization_rejects_raw_source_corruption(tmp_path):
    source = corpus(tmp_path)
    (source / "valid.txt").write_text("changed")
    with pytest.raises(ValueError, match="Pinned raw corpus changed"):
        retokenize(source, tmp_path / "tokens", vocab=4)


def test_retokenized_cache_survives_relocation_without_rewriting_provenance(tmp_path):
    source, tokens = corpus(tmp_path), tmp_path / "tokens"
    original = retokenize(source, tokens, vocab=4)
    moved_source, moved_tokens = tmp_path / "moved-source", tmp_path / "moved-tokens"
    shutil.copytree(source, moved_source)
    shutil.copytree(tokens, moved_tokens)
    before = (moved_tokens / "manifest.json").read_bytes()
    assert retokenize(moved_source, moved_tokens, vocab=4) == original
    assert (moved_tokens / "manifest.json").read_bytes() == before
