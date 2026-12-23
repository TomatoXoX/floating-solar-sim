from pathlib import Path

import pytest
import yaml

from fpvsim.cli import main
from fpvsim.dynamic_study import build_dynamic_study, run_dynamic_study, summarise
from fpvsim.study import build_study, read_config, run_study

EXAMPLE = Path(__file__).parents[1] / "examples" / "reservoir.yaml"


def config():
    cfg = read_config(EXAMPLE)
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
    main(["static", str(study), "-o", str(out)])
    assert len(out.read_text().splitlines()) == 5


def small_dynamic():
    cfg = config()
    cfg["array"] |= dict(columns=4, rows=3)
    cfg["mooring"]["lines_per_side"] = 1
    cfg["dynamic"] |= dict(duration=12, ramp=5)
    return cfg


def test_dynamic_study_runs_and_is_repeatable():
    study = build_dynamic_study(small_dynamic())
    a, b = summarise(study, run_dynamic_study(study)), summarise(study, run_dynamic_study(study))
    assert a == b
    assert a["peak_line_tension_N"] > 0 and a["peak_connector_load_N"] > 0


def test_dynamic_cli(tmp_path, capsys):
    study, out = tmp_path / "s.yaml", tmp_path / "h.csv"
    study.write_text(yaml.safe_dump(small_dynamic()))
    main(["dynamic", str(study), "-o", str(out)])
    assert "peak_connector_load_N" in capsys.readouterr().out
    assert out.read_text().startswith("time_s,")


def test_missing_dynamic_section_is_explained():
    cfg = config()
    del cfg["dynamic"]
    with pytest.raises(ValueError, match="dynamic"):
        build_dynamic_study(cfg)


def coupled():
    cfg = small_dynamic()
    cfg["array"] |= dict(columns=2, rows=2)
    cfg["dynamic"]["time_step"] = 0.003
    cfg["dynamic"]["waves"] = dict(type="regular", height=0.1, period=3, from_deg=0)
    cfg["dynamic"]["hydro"] = dict(method="capytaine", panels=5, damping_heave=0, damping_surge=100)
    return cfg


def test_dynamic_study_with_capytaine(tmp_path, monkeypatch):
    pytest.importorskip("capytaine")
    monkeypatch.setattr("fpvsim.dynamic_study.CACHE", tmp_path)
    study = build_dynamic_study(coupled())
    assert study.body.added_mass.shape == (24, 24)
    assert summarise(study, run_dynamic_study(study))["peak_line_tension_N"] > 0
    cfg = coupled()
    cfg["dynamic"]["waves"] = None
    with pytest.raises(ValueError, match="needs waves"):
        build_dynamic_study(cfg)
    cfg["dynamic"]["hydro"]["method"] = "guess"
    with pytest.raises(ValueError, match="must be"):
        build_dynamic_study(cfg)


def test_hydro_cli_prints_constants(tmp_path, monkeypatch, capsys):
    pytest.importorskip("capytaine")
    monkeypatch.setattr("fpvsim.cli.CACHE", tmp_path / "cache")
    study = tmp_path / "s.yaml"
    study.write_text(yaml.safe_dump(coupled()))
    assert main(["hydro", str(study), "--patch", "1", "--panels", "5"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert float(next(l for l in lines if "added_mass_heave" in l).split()[1]) == pytest.approx(5300, rel=0.05)
