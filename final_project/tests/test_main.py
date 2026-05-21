from __future__ import annotations

import runpy

import pytest


def test_main_raises_system_exit_with_run_cli_code(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr('final_project.gigavibe.cli.run_cli', lambda: 7)

    with pytest.raises(SystemExit, match='7'):
        _ = runpy.run_module('final_project.gigavibe.main', run_name='__main__')
