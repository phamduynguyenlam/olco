from pathlib import Path

import pytest

from utils import logging_utils


def test_checkpoint_replace_retries_windows_lock(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'checkpoint.pt'
    logging_utils.save_checkpoint(checkpoint, {'step': 1})
    original_replace = Path.replace
    delays = []
    attempts = []

    def intermittent_lock(source, target):
        attempts.append(source)
        assert logging_utils.load_checkpoint_data(source)['step'] == 2
        if len(attempts) <= 2:
            assert logging_utils.load_checkpoint_data(target)['step'] == 1
            error = PermissionError('simulated sharing error')
            error.winerror = 5 if len(attempts) == 1 else 32
            raise error
        return original_replace(source, target)

    monkeypatch.setattr(Path, 'replace', intermittent_lock)
    monkeypatch.setattr(logging_utils, 'sleep', delays.append)
    logging_utils.save_checkpoint(checkpoint, {'step': 2})
    assert len(attempts) == 3 and delays == [0.1, 0.2]
    assert logging_utils.load_checkpoint_data(checkpoint)['step'] == 2
    assert not checkpoint.with_suffix('.tmp').exists()


@pytest.mark.parametrize('winerror,expected_attempts', [(33, 8), (None, 1)])
def test_checkpoint_replace_failure_keeps_both_versions(tmp_path, monkeypatch, winerror, expected_attempts):
    checkpoint = tmp_path / 'checkpoint.pt'
    logging_utils.save_checkpoint(checkpoint, {'step': 1})
    attempts = []

    def denied(source, target):
        attempts.append(source)
        error = PermissionError('simulated permanent failure')
        error.winerror = winerror
        raise error

    monkeypatch.setattr(Path, 'replace', denied)
    monkeypatch.setattr(logging_utils, 'sleep', lambda _: None)
    with pytest.raises(PermissionError, match='permanent failure'):
        logging_utils.save_checkpoint(checkpoint, {'step': 2})
    assert len(attempts) == expected_attempts
    assert logging_utils.load_checkpoint_data(checkpoint)['step'] == 1
    assert logging_utils.load_checkpoint_data(checkpoint.with_suffix('.tmp'))['step'] == 2
