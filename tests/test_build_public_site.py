"""Tests for the public-site builder: the same-origin gate and the publication changes."""
import hashlib
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("build_public_site", REPO / "scripts/build_public_site.py")
bps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bps)

CSP = bps.csp()
INLINE = "document.getElementById('seed').addEventListener('change',e=>{})"
INLINE_HASH = bps.script_hash(INLINE)
REPORT = "reports/r/index.html"


def page(body="", head="", hashes=(), csp=None):
    policy = bps.csp(hashes) if csp is None else csp
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f'<meta http-equiv="Content-Security-Policy" content="{policy}">'
        '<meta name="referrer" content="strict-origin-when-cross-origin">'
        f"<title>t</title>{head}</head><body>{body}</body></html>"
    )


@pytest.fixture
def site(tmp_path):
    """A small built site that passes the gate, like the real hub."""
    root = tmp_path / "site"
    (root / "assets").mkdir(parents=True)
    (root / "reports/r").mkdir(parents=True)
    (root / ".nojekyll").touch()
    (root / "index.html").write_text(page(
        head=(
            f'<link rel="canonical" href="{bps.SITE_URL}">'
            '<link rel="icon" href="assets/favicon.svg"><link rel="stylesheet" href="assets/site.css">'
            '<script src="assets/site.js" defer></script>'
        ),
        body=(
            '<a href="https://github.com/kudratsingh/physical-ai-foundations">GitHub</a>'
            '<img src="assets/favicon.svg" alt="">'
            '<video controls muted><source src="reports/r/v.mp4" type="video/mp4"></video>'
            '<div style="background: url(assets/favicon.svg)"></div>'
        ),
    ))
    (root / "assets/site.js").write_text('"use strict";\nfetch("project-data.json").then(r => r.json());\n')
    (root / "assets/site.css").write_text("body{background:url('favicon.svg')}\n")
    (root / "assets/favicon.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"><circle r="4"/></svg>\n')
    (root / REPORT).write_text(page(body=f"<select id=seed></select><script>{INLINE}</script>", hashes=[INLINE_HASH]))
    (root / "reports/r/v.mp4").write_bytes(b"\x00\x00\x00\x18ftypisom" + bytes(range(256)))
    (root / "reports/r/data.json").write_text('{"command": ["~/proj/.venv/bin/python"]}\n')
    (root / "project-data.json").write_text("{}\n")
    return root


def gate(root):
    bps.check_site(root, {REPORT: {INLINE_HASH}})


def test_clean_site_passes(site):
    gate(site)


def test_inline_allowlist_is_explicit(site):
    with pytest.raises(ValueError, match="inline allowlist"):
        bps.check_site(site, {})


EXTERNAL = ["https://cdn.example.com/x", "//cdn.example.com/x", "http://cdn.example.com/x", " \\\\cdn.example.com/x",
            "data:image/png;base64,AAAA"]


@pytest.mark.parametrize("url", EXTERNAL)
@pytest.mark.parametrize("markup", [
    '<script src="{u}"></script>',
    '<link rel="stylesheet" href="{u}">',
    '<link rel="modulepreload" href="{u}">',
    '<link rel="icon" href="{u}">',
    '<iframe src="{u}"></iframe>',
    '<frame src="{u}">',
    '<object data="{u}"></object>',
    '<embed src="{u}">',
    '<img src="{u}" alt="">',
    '<img srcset="a.png 1x, {u} 2x" alt="">',
    '<video src="{u}"></video>',
    '<video poster="{u}"></video>',
    '<audio src="{u}"></audio>',
    '<video><source src="{u}"></video>',
    '<video><track src="{u}"></video>',
    '<form action="{u}"></form>',
    '<button formaction="{u}">x</button>',
    '<base href="{u}">',
    '<svg><image href="{u}"/></svg>',
])
def test_element_source_with_scheme_or_host_fails(site, markup, url):
    (site / "index.html").write_text(page(body=markup.format(u=url)))
    with pytest.raises(ValueError, match="scheme or host"):
        gate(site)


def test_external_anchor_links_stay_allowed(site):
    (site / "index.html").write_text(page(body='<a href="https://example.org/">x</a><a href="//example.org/">y</a>'))
    gate(site)


def test_canonical_must_name_this_site(site):
    (site / "index.html").write_text(page(head='<link rel="canonical" href="https://example.org/">'))
    with pytest.raises(ValueError, match="scheme or host"):
        gate(site)


CSS_URLS = [
    "body{background:url(https://cdn.example.com/a.png)}",
    "body{background:url('//cdn.example.com/a.png')}",
    'body{background:url("http://cdn.example.com/a.png")}',
]
CSS_IMPORTS = ["@import 'https://fonts.example.com/a.css';", '@import url("//fonts.example.com/a.css");']


@pytest.mark.parametrize("css", CSS_URLS + CSS_IMPORTS)
@pytest.mark.parametrize("where", ["file", "style element"])
def test_css_url_or_import_with_scheme_or_host_fails(site, css, where):
    if where == "file":
        (site / "assets/site.css").write_text(css)
    else:
        (site / "index.html").write_text(page(head=f"<style>{css}</style>"))
    with pytest.raises(ValueError, match="CSS"):
        gate(site)


@pytest.mark.parametrize("css", CSS_URLS)
def test_css_url_in_style_attribute_fails(site, css):
    declaration = css[css.index("{") + 1:-1].replace('"', "'")
    (site / "index.html").write_text(page(body=f'<div style="{declaration}"></div>'))
    with pytest.raises(ValueError, match="CSS"):
        gate(site)


@pytest.mark.parametrize("js", [
    'fetch("https://api.example.com/x")',
    "fetch('//api.example.com/x')",
    "fetch(`http://api.example.com/x`)",
    'import("https://cdn.example.com/m.js")',
    "importScripts('https://cdn.example.com/w.js')",
    'import x from "https://cdn.example.com/m.js"',
])
def test_js_loads_with_scheme_or_host_fail(site, js):
    (site / "assets/site.js").write_text(js + "\n")
    with pytest.raises(ValueError, match="scheme or host"):
        gate(site)


def test_unlisted_inline_script_fails_even_when_csp_allows_it(site):
    other = "window.x = 1"
    (site / "index.html").write_text(page(body=f"<script>{other}</script>", hashes=[bps.script_hash(other)]))
    with pytest.raises(ValueError, match="inline allowlist"):
        gate(site)


def test_edited_allowlisted_script_fails(site):
    edited = INLINE + ";"
    (site / REPORT).write_text(page(body=f"<script>{edited}</script>", hashes=[bps.script_hash(edited)]))
    with pytest.raises(ValueError, match="inline allowlist"):
        gate(site)


@pytest.mark.parametrize("src", ["assets/other.js", "reports/r/site.js", "/assets/site.js"])
def test_script_src_other_than_site_js_fails(site, src):
    (site / "index.html").write_text(page(head=f'<script src="{src}"></script>'))
    with pytest.raises(ValueError, match="other than assets/site.js"):
        gate(site)


@pytest.mark.parametrize("name", ["assets/extra.js", "reports/r/app.mjs", "reports/r/x.cjs", "assets/SITE2.JS"])
def test_extra_script_files_fail(site, name):
    (site / name).write_text("1\n")
    with pytest.raises(ValueError, match="script file other than"):
        gate(site)


def test_svg_with_script_fails(site):
    (site / "assets/favicon.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"><script>1</script></svg>')
    with pytest.raises(ValueError, match="inline allowlist"):
        gate(site)


@pytest.mark.parametrize("api", bps.FORBIDDEN_APIS)
@pytest.mark.parametrize("where", ["site.js", "html"])
def test_forbidden_apis_fail(site, api, where):
    snippet = f"const x = 1; /* {api} */"
    if where == "site.js":
        (site / "assets/site.js").write_text(snippet + "\n")
    else:
        (site / "index.html").write_text(page(body=f"<p>{snippet}</p>"))
    with pytest.raises(ValueError, match="forbidden API"):
        gate(site)


@pytest.mark.parametrize("name", ["reports/r/data.json", "reports/r/notes.md", "reports/r/run.py", "index.html"])
@pytest.mark.parametrize("path", ["/Users/someone/x", "/home/someone/x", "C:\\Users\\someone\\x"])
def test_home_paths_in_served_text_fail(site, name, path):
    if name.endswith(".html"):
        (site / name).write_text(page(body=f"<p>{path}</p>"))
    else:
        (site / name).write_text(json.dumps({"p": path}) + "\n")
    with pytest.raises(ValueError, match="/Users/ or /home/"):
        gate(site)


@pytest.mark.parametrize("html", [
    page().replace('<meta http-equiv="Content-Security-Policy" content="' + CSP + '">', ""),
    page(csp=CSP.replace("script-src 'self'", "script-src 'self' https:")),
    page().replace('<meta name="referrer" content="strict-origin-when-cross-origin">', ""),
    page(head=f'<meta http-equiv="Content-Security-Policy" content="{CSP}">'),
    '<!doctype html><html><head><meta name="viewport" content="x"><meta charset="utf-8">'
    f'<title>t</title><meta http-equiv="Content-Security-Policy" content="{CSP}">'
    '<meta name="referrer" content="strict-origin-when-cross-origin"></head></html>',
])
def test_pages_need_the_csp_and_referrer_meta(site, html):
    (site / "index.html").write_text(html)
    with pytest.raises(ValueError, match="CSP meta|referrer"):
        gate(site)


@pytest.mark.parametrize("markup", ['<img src="a.png" onerror="x()" alt="">', '<a href="javascript:x()">x</a>'])
def test_inline_handlers_and_javascript_urls_fail(site, markup):
    (site / "index.html").write_text(page(body=markup))
    with pytest.raises(ValueError, match="event handler|javascript:"):
        gate(site)


def test_hidden_files_fail(site):
    (site / "reports/r/.env").write_text("X=1\n")
    with pytest.raises(ValueError, match="hidden file"):
        gate(site)


def test_gate_reports_every_problem(site):
    (site / "assets/extra.js").write_text("1\n")
    (site / "reports/r/data.json").write_text('"/home/someone/x"\n')
    with pytest.raises(ValueError) as error:
        gate(site)
    assert "assets/extra.js" in str(error.value) and "reports/r/data.json" in str(error.value)


@pytest.mark.parametrize("before, after", [
    ('"/Users/alice/Robotics/repo/.venv/bin/python"', '"~/Robotics/repo/.venv/bin/python"'),
    ("cd /home/bob/work && run", "cd ~/work && run"),
    ("home is /Users/alice", "home is ~"),
    ("a/home/bob/x and /usr/local/bin", "a/home/bob/x and /usr/local/bin"),
    ("https://example.org/home/x", "https://example.org/home/x"),
])
def test_redact_home_paths(before, after):
    assert bps.redact_home_paths(before)[0] == after


def test_publish_report_records_both_hashes_for_changed_files(tmp_path):
    origin = tmp_path / "evidence/study"
    origin.mkdir(parents=True)
    raw_html = f'<!doctype html><html lang="en"><meta charset="utf-8"><title>r</title><script>{INLINE}</script></html>'
    raw_json = '{"command": ["/Users/alice/repo/.venv/bin/python", "-m", "x"]}\n'
    video = b"\x00\x00\x00\x18ftypisom" + bytes(range(256))
    (origin / "index.html").write_text(raw_html)
    (origin / "data_provenance.json").write_text(raw_json)
    (origin / "clean.json").write_text('{"ok": true}\n')
    (origin / "video.mp4").write_bytes(video)
    output = tmp_path / "site"
    (output / "assets").mkdir(parents=True)
    (output / "assets/favicon.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>\n')

    records = {r["path"]: r for r in bps.publish_report(origin, output / "reports/r", output)}

    def digest(data):
        return hashlib.sha256(data).hexdigest()

    data = records["reports/r/data_provenance.json"]
    published = (output / "reports/r/data_provenance.json").read_bytes()
    assert data["sha256"] == digest(raw_json.encode()) and data["bytes"] == len(raw_json)
    assert data["published_sha256"] == digest(published) and data["published_bytes"] == len(published)
    assert data["changes"] == [bps.HOME_REDACTION]
    assert json.loads(published)["command"][0] == "~/repo/.venv/bin/python"

    html = records["reports/r/index.html"]
    page_text = (output / "reports/r/index.html").read_text()
    assert html["sha256"] == digest(raw_html.encode())
    assert html["published_sha256"] == digest(page_text.encode())
    assert html["changes"] == [bps.META_INJECTION]
    assert page_text.startswith(
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        f'<meta http-equiv="Content-Security-Policy" content="{bps.csp([INLINE_HASH])}">'
        '<meta name="referrer" content="strict-origin-when-cross-origin">'
        '<link rel="icon" type="image/svg+xml" href="../../assets/favicon.svg">'
    )
    assert f"script-src 'self' '{INLINE_HASH}';" in page_text

    for name, raw in (("clean.json", b'{"ok": true}\n'), ("video.mp4", video)):
        record = records[f"reports/r/{name}"]
        assert record == {"path": f"reports/r/{name}", "sha256": digest(raw), "bytes": len(raw)}
        assert (output / "reports/r" / name).read_bytes() == raw

    bps.check_site(output, {REPORT: {INLINE_HASH}})


def test_injection_needs_a_charset_anchor():
    with pytest.raises(ValueError, match="meta charset"):
        bps.inject_meta("<html><title>x</title></html>", set(), "favicon.svg")


def test_committed_hub_pages_pass_the_gate(tmp_path):
    root = tmp_path / "site"
    root.mkdir()
    for name in ("index.html", "so101.html"):
        shutil.copy2(REPO / "docs" / name, root / name)
    shutil.copytree(REPO / "docs/assets", root / "assets")
    bps.check_site(root)


def test_hub_pages_carry_the_csp_the_gate_expects():
    for name in ("index.html", "so101.html"):
        text = (REPO / "docs" / name).read_text()
        assert f'<meta http-equiv="Content-Security-Policy" content="{CSP}">' in text


def test_inline_allowlist_matches_report_pages_only():
    assert set(bps.INLINE_SCRIPTS) == {
        "reports/retention-strength/index.html", "reports/teacher-retention/index.html",
    }


@pytest.mark.slow
def test_real_build_from_the_pinned_snapshot_passes(tmp_path):
    """Build the published site exactly as the Pages workflow does."""
    commit = json.loads((REPO / "docs/project.json").read_text())["source_commit"]
    if subprocess.run(["git", "-C", str(REPO), "cat-file", "-e", f"{commit}^{{commit}}"],
                      capture_output=True).returncode:
        pytest.skip("research snapshot commit is not in this clone")
    source = tmp_path / "source"
    subprocess.run(["git", "-C", str(REPO), "worktree", "add", "--detach", "--quiet", str(source), commit],
                   check=True)
    try:
        bps.build(source, tmp_path / "site")
    finally:
        subprocess.run(["git", "-C", str(REPO), "worktree", "remove", "--force", str(source)], check=True)
    provenance = json.loads((tmp_path / "site/provenance.json").read_text())
    changed = [r for r in provenance["report_files"] if "changes" in r]
    assert provenance["research_source_commit"] == commit
    assert provenance["report_files_changed_for_publication"] == len(changed)
    assert {r["path"] for r in changed if bps.HOME_REDACTION in r["changes"]} == {
        "reports/pickcube-baselines/data_provenance.json",
    }
