from __future__ import annotations

from scripts import export_site_data as site


def test_committed_site_matches_reports():
    assert site.check() == 0


def test_check_fails_when_html_diverges_from_reports(tmp_path, monkeypatch):
    html = site.HTML_PATH.read_text(encoding="utf-8")
    drifted = html.replace('data-num="params_m">1,76<', 'data-num="params_m">9,99<')
    assert drifted != html
    target = tmp_path / "index.html"
    target.write_text(drifted, encoding="utf-8", newline="\n")
    monkeypatch.setattr(site, "HTML_PATH", target)
    assert site.build_outputs()[1] == html
    assert site.check() == 1
