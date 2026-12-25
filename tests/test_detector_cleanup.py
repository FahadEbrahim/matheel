"""Deterministic process-group cleanup failures on restricted POSIX hosts."""

import os
import subprocess
import traceback
from unittest.mock import Mock

import pytest

from matheel.external_detectors import common


pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")


@pytest.fixture
def denied_group(monkeypatch):
    child = Mock(pid=1234, returncode=0)
    child.poll.return_value = 0

    def launch(*args, stdout, **kwargs):
        stdout.write(b"PRIVATE_SOURCE")
        stdout.flush()
        return child

    monkeypatch.setattr(common.subprocess, "Popen", launch)
    monkeypatch.setattr(common.os, "killpg", Mock(side_effect=PermissionError("PRIVATE_GROUP")))
    return child


def test_group_denial_after_exit_preserves_output_limit(tmp_path, denied_group):
    with pytest.raises(common.DetectorError, match="max_output_bytes") as failure:
        common.run_local(["detector"], cwd=tmp_path, timeout_seconds=1, max_output_bytes=1)
    denied_group.kill.assert_not_called()
    denied_group.wait.assert_called_once()
    assert "PermissionError" in failure.value.__notes__[0]
    assert "PRIVATE" not in "".join(traceback.format_exception(failure.value))


def test_group_denial_kills_and_reaps_running_child(tmp_path, denied_group, monkeypatch):
    denied_group.poll.return_value = None
    monkeypatch.setattr(common, "time", Mock(monotonic=Mock(side_effect=[0.0, 2.0])))
    with pytest.raises(common.DetectorTimeoutError, match="timeout_seconds") as failure:
        common.run_local(["detector"], cwd=tmp_path, timeout_seconds=1)
    denied_group.kill.assert_called_once()
    denied_group.wait.assert_called_once()
    assert "PermissionError" in failure.value.__notes__[0]


def test_failed_child_kill_and_wait_keep_diagnostics_private(tmp_path, denied_group):
    denied_group.poll.return_value = None
    denied_group.kill.side_effect = PermissionError("PRIVATE_CHILD")
    denied_group.wait.side_effect = subprocess.TimeoutExpired(["PRIVATE_COMMAND"], 1)
    with pytest.raises(common.DetectorError, match="max_output_bytes") as failure:
        common.run_local(["detector"], cwd=tmp_path, timeout_seconds=1, max_output_bytes=1)
    assert 0 < denied_group.wait.call_args.kwargs["timeout"] <= 2
    assert len(failure.value.__notes__) == 3
    assert "TimeoutExpired" in failure.value.__notes__[-1]
    assert "PRIVATE" not in "".join(traceback.format_exception(failure.value))


def test_cleanup_failure_alone_rejects_successful_scores(tmp_path, denied_group):
    with pytest.raises(common.DetectorError, match="cleanup failed") as failure:
        common.run_local(["detector"], cwd=tmp_path, timeout_seconds=1)
    denied_group.wait.assert_called_once()
    assert "PRIVATE" not in "".join(traceback.format_exception(failure.value))


def test_vanished_group_is_normal_after_child_exit(tmp_path, denied_group, monkeypatch):
    monkeypatch.setattr(common.os, "killpg", Mock(side_effect=ProcessLookupError()))
    assert common.run_local(["detector"], cwd=tmp_path, timeout_seconds=1) == "PRIVATE_SOURCE"
    denied_group.kill.assert_not_called()
    denied_group.wait.assert_called_once()
