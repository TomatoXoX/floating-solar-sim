from pathlib import Path

import yaml

from fpvsim.cli import main
from fpvsim.study import build_study, run_study

EXAMPLE = Path(__file__).parents[1] / "examples" / "reservoir.yaml"


def config():
    cfg = yaml.safe_load(EXAMPLE.read_text())
    cfg["wind"]["directions"] = [0, 60]
    cfg["water_levels"] = [100, 110]
    return cfg


def test_every_case_is_reported():
    df = run_study(build_study(config()))
    assert len(df) == 4
    assert (df.error == "").all()
    assert (df.max_tension_N > 0).all()


def test_criteria_decide_pass_or_fail():
    cfg = config()
    cfg["criteria"]["minimum_safety_factor"] = 1e6
    assert not run_study(build_study(cfg)).passes.any()
    cfg["criteria"] = dict(minimum_safety_factor=0, maximum_offset=1e6)
    assert run_study(build_study(cfg)).passes.all()


def test_cli_writes_csv(tmp_path):
    study, out = tmp_path / "s.yaml", tmp_path / "out" / "r.csv"
    study.write_text(yaml.safe_dump(config()))
    main([str(study), "-o", str(out)])
    assert len(out.read_text().splitlines()) == 5
