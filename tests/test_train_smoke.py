import json

import pytest

import train


@pytest.mark.parametrize("method", ["lejepa", "simclr", "simsiam"])
def test_one_epoch_end_to_end(method, tmp_path):
    result = train.main(["--method", method, "--config", "configs/smoke.yaml",
                         "--runs-dir", str(tmp_path / "runs"), "--results-dir", str(tmp_path / "results")])
    for key in ["knn_top1", "effective_rank", "linear_top1_100pct", "linear_top1_10pct"]:
        assert key in result
    saved = tmp_path / "results" / "smoke" / method / "fake" / "s0.json"
    assert json.loads(saved.read_text())["method"] == method
    assert (tmp_path / "runs" / "smoke" / method / "fake" / "s0" / "last.pt").exists()


def test_resume_refuses_a_checkpoint_from_a_different_config(tmp_path):
    common = ["--method", "lejepa", "--config", "configs/smoke.yaml", "--skip-eval",
              "--runs-dir", str(tmp_path / "runs"), "--results-dir", str(tmp_path / "results")]
    train.main(common + ["--set", "method.lamb=0.05"])
    with pytest.raises(SystemExit, match="method.lamb"):
        train.main(common + ["--set", "method.lamb=0.2", "--resume"])
    # Same config resumes fine (already finished: no epochs left, no error).
    train.main(common + ["--set", "method.lamb=0.05", "--resume", "--set", "data.num_workers=0"])
