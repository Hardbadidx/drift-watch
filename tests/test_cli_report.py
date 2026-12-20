import os

from driftwatch.__main__ import main
from driftwatch.monitor import fit_reference, monitor, read_csv
from driftwatch.report import render_html

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF = os.path.join(ROOT, "data", "reference.csv")
SCHEMA = os.path.join(ROOT, "data", "schema.json")


def sample(name):
    return os.path.join(ROOT, "data", "samples", name + ".csv")


def test_cli_ok_and_alert_exit_codes(tmp_path, capsys):
    assert main([REF, sample("clean"), "--schema", SCHEMA, "--fail-on-alert"]) == 0
    out = tmp_path / "r.html"
    js = tmp_path / "r.json"
    code = main([REF, sample("missing_spike_credit_score"), "--schema", SCHEMA, "--html", str(out), "--json", str(js), "--fail-on-alert"])
    assert code == 1
    text = capsys.readouterr().out
    assert "credit_score" in text and "More missing values" in text
    page = out.read_text(encoding="utf-8")
    assert "ALERT" in page and "credit_score" in page and "<svg" in page
    assert js.read_text().startswith("{")


def test_html_escapes_column_names():
    t = read_csv("a,<b>\n1,x\n2,y\n", is_text=True)
    p = fit_reference(t)
    page = render_html(monitor(p, t))
    assert "&lt;b&gt;" in page and "<b>&lt;" in page
