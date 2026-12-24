import base64
import json

import numpy as np
import pytest
import yaml

from fpvsim.cli import main
from fpvsim.dynamic_study import build_dynamic_study, run_dynamic_study
from fpvsim.view import check_size, page_data
from test_study import small_dynamic


def unpack(p, channels):
    return np.frombuffer(base64.b64decode(p["data"]), "<i2").reshape(-1, channels) * p["scale"]


def test_page_holds_the_simulated_motion():
    study = build_dynamic_study(small_dynamic())
    r = run_dynamic_study(study, track_step=0.1)
    d = page_data(study, r, "x")
    frames, n = len(d["frames"]), study.base.array.count
    floats = unpack(d["floats"], 7).reshape(frames, n, 7)
    # Mean displacement matches the result, sampled at the same times
    same = np.isin(r.time.round(4), d["frames"])
    assert floats[..., :2].mean(1)[np.isin(d["frames"], r.time.round(4))] == pytest.approx(r.offset[same], abs=1e-3)
    assert floats[..., 6].max(1)[np.isin(d["frames"], r.time.round(4))] == pytest.approx(r.connector[same], rel=1e-3, abs=1)
    # Lines run from their anchor to a float
    nodes = unpack(d["lines"], 3).reshape(frames, len(study.base.lines), d["lines"]["nodes"], 3)
    for i, line in enumerate(study.base.lines):
        assert nodes[0, i, 0] == pytest.approx([*line.anchor[:2], line.anchor[2] - study.water_level], abs=0.01)
        assert nodes[0, i, -1, :2] == pytest.approx(line.fairlead, abs=0.05)


def test_recording_does_not_change_the_result():
    study = build_dynamic_study(small_dynamic())
    a, b = run_dynamic_study(study), run_dynamic_study(study, track_step=0.1)
    assert a.track is None and (a.tension == b.tension).all() and (a.offset == b.offset).all()


def test_view_cli_writes_a_self_contained_page(tmp_path):
    study, page = tmp_path / "a<b.yaml", tmp_path / "out" / "p.html"
    study.write_text(yaml.safe_dump(small_dynamic()))
    assert main(["view", str(study), "--duration", "8", "--no-open", "-o", str(page)]) == 0
    text = page.read_text(encoding="utf-8")
    assert "<title>a&lt;b</title>" in text and "@DATA@" not in text and "<script src" not in text and "<link" not in text
    data = json.loads(text.split('type="application/json">')[1].split("</script>")[0])
    assert data["name"] == "a<b" and data["frames"][-1] == pytest.approx(7.9, abs=0.15)


def test_view_problems_are_explained(tmp_path, capsys):
    assert main(["view", str(tmp_path / "missing.yaml")]) == 2
    assert "error:" in capsys.readouterr().err
    study = build_dynamic_study(small_dynamic())
    object.__setattr__(study, "duration", 1e6)
    with pytest.raises(ValueError, match="too long to view"):
        check_size(study)
