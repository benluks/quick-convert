import json
from unittest.mock import Mock

import pytest

from quick_convert.pipelines.benchmarking.calibration import calibrate


def test_calibration_continues_after_oom(tmp_path, monkeypatch):
    plan = Mock()
    plan.missing_extras.return_value = ()
    compose = Mock(return_value=plan)
    monkeypatch.setattr("quick_convert.pipelines.benchmarking.calibration.compose_dependency_plan", compose)
    output = tmp_path / "calibration"

    def trial(command, directory):
        directory.mkdir()
        if directory.name == "3s_b64":
            return {"status": "oom", "returncode": 1}
        assert json.loads((output / "results.json").read_text())[0]["status"] == "oom"
        assert "trainer.train_dataloader_kwargs.batch_size=128" in command
        return {"status": "completed", "metrics": [{"audio_seconds_per_second": 300}]}

    results = calibrate(output, [3], [192, 384], [], run_trial_fn=trial)
    assert [result["status"] for result in results] == ["oom", "completed"]
    compose.assert_called_once()
    assert results[1]["quadratic_cost"] == 1152
    assert json.loads((output / "results.json").read_text()) == results


def test_calibration_missing_dependencies(tmp_path, monkeypatch):
    output = tmp_path / "calibration"
    plan = Mock()
    plan.missing_extras.return_value = ("training",)
    plan.uv_command = "uv sync --extra training --extra transformers"
    compose = Mock(return_value=plan)
    monkeypatch.setattr("quick_convert.pipelines.benchmarking.calibration.compose_dependency_plan", compose)
    trial = Mock()
    overrides = ["system.online_encoders.speaker=null"]
    with pytest.raises(RuntimeError, match="Missing extras: training.*uv sync --extra training"):
        calibrate(output, [3], [192], overrides, run_trial_fn=trial)
    trial.assert_not_called()
    assert not output.exists()
    config, applied = compose.call_args.args
    assert config == "benchmark_training_librispeech"
    assert overrides[0] in applied
    assert "trainer.train_dataloader_kwargs.batch_size=64" in applied
