import pytest


def test_failed_save_preserves_previous_checkpoint(tmp_path, monkeypatch):
    from scripts import train_vit

    path = tmp_path / "models" / "example.pth"
    train_vit.save_checkpoint({"epoch": 1}, path)

    def fail_save(checkpoint, file):
        file.write(b"partial")
        raise OSError("Disk full")

    monkeypatch.setattr(train_vit.torch, "save", fail_save)
    with pytest.raises(OSError, match="Disk full"):
        train_vit.save_checkpoint({"epoch": 2}, path)
    assert train_vit.torch.load(path, weights_only=True) == {"epoch": 1}
    assert list(path.parent.iterdir()) == [path]
