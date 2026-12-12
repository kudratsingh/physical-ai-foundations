"""Build the public documentation hub from an explicitly pinned research tree.

Standard library only. No training, checkpoint loading, or changes to the
research results. The source checkout is separate from main's documentation
checkout.

The hub is served from kudratsingh.github.io, an origin it shares with other
sites. Any script it serves runs as 'self' there and can reach the origin's
storage, so after the copy the whole output must pass a same-origin gate
(``check_site``) before it can be published. Report files are copied unchanged
except for two recorded publication changes: absolute home-directory paths are
rewritten to ``~``, and every report page gets a Content-Security-Policy meta
tag, a referrer meta tag and a link to the hub's favicon (without one, browsers
request /favicon.ico from the root of the shared origin, which is not ours).
"""

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

SITE_URL = "https://kudratsingh.github.io/physical-ai-foundations/"
SITE_SCRIPT = "assets/site.js"
CSP_TEMPLATE = (
    "default-src 'none'; script-src {script_src}; style-src 'self' 'unsafe-inline'; "
    "img-src 'self'; media-src 'self'; connect-src 'self'; base-uri 'none'; "
    "object-src 'none'; form-action 'none'"
)
REFERRER_POLICY = "strict-origin-when-cross-origin"

# The only inline scripts allowed anywhere in the output, by page. Each is the
# one-line seed selector of a pinned report: it toggles `hidden` on groups of
# videos and pauses the hidden ones. A new or edited inline script fails the
# gate until it is reviewed and its CSP hash is added here.
INLINE_SCRIPTS = {
    "reports/retention-strength/index.html": {"sha256-e2gti7RcP1ZMHIr3y5Z/BlhXXXFcA5DErNU0JNJ/Htc="},
    "reports/teacher-retention/index.html": {"sha256-h3DhwJU8vmK7uOvVnjmk3vgjIKFBR883ieYXCrCEyd8="},
}

# Storage, messaging and string-to-code APIs. Served code using them could
# reach other sites on the shared origin. None is used today.
FORBIDDEN_APIS = (
    "localStorage", "sessionStorage", "document.cookie", "serviceWorker", "postMessage",
    "eval(", "new Function", "innerHTML", "outerHTML", "insertAdjacentHTML", "document.write",
)
# Elements whose src/href makes the browser load something. `<a href>` is a
# navigation the visitor chooses, so external links stay allowed.
SOURCE_TAGS = {
    "script", "link", "iframe", "frame", "object", "embed", "img", "video", "audio",
    "source", "track", "base", "image", "use", "feimage",
}
SOURCE_ATTRS = ("src", "href", "xlink:href")
# Attributes that load from or send to a URL on any element.
URL_ATTRS = ("poster", "data", "action", "formaction", "srcset", "imagesrcset", "ping", "background")
SRCSET_ATTRS = {"srcset", "imagesrcset"}
HTML_SUFFIXES = {".html", ".htm"}
SCRIPT_SUFFIXES = {".js", ".mjs", ".cjs"}
ALLOWED_DOTFILES = {".nojekyll"}
HOME_PATH = re.compile(r"[/\\](?:Users|home)[/\\]")
# An absolute macOS or Linux home directory, `/Users/<name>` or `/home/<name>`,
# not preceded by a path character (`a/home/b` is left for the gate to reject).
HOME_PREFIX = re.compile(r"(?<![\w.~/\\:-])/(?:Users|home)/[^/\s\"'<>\\]+(?=/|[\s\"'<>]|$)")
CSS_URL = re.compile(r"url\(\s*(['\"]?)(.*?)\1\s*\)", re.I | re.S)
CSS_IMPORT = re.compile(r"@import\s+(['\"])(.*?)\1", re.I | re.S)
JS_LOADS = re.compile(r"\b(fetch|import|importScripts)\s*\(\s*(['\"`])(.*?)\2", re.S)
JS_STATIC_IMPORT = re.compile(r"\b(?:import|from)\s*(['\"])(.*?)\1")
HOME_REDACTION = "absolute home-directory path rewritten to ~"
META_INJECTION = "Content-Security-Policy and referrer meta tags and favicon link injected after <meta charset>"
FAVICON = "assets/favicon.svg"


class LocalLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if key in ("src", "href", "poster") and value:
                parsed = urlsplit(value)
                if not parsed.scheme and not parsed.netloc and parsed.path:
                    self.links.append(unquote(parsed.path))


class PageScan(HTMLParser):
    """Collect the elements, scripts and styles of one HTML or SVG document."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tags = []  # (tag, {attribute: value}) in document order
        self.scripts = []  # (src or None, inline text)
        self.styles = []
        self._script = None
        self._style = None

    def handle_starttag(self, tag, attrs):
        values = {key: value or "" for key, value in attrs}
        self.tags.append((tag, values))
        if tag == "script":
            self._script = (values.get("src"), [])
        elif tag == "style":
            self._style = []

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_data(self, data):
        if self._script is not None:
            self._script[1].append(data)
        elif self._style is not None:
            self._style.append(data)

    def handle_endtag(self, tag):
        if tag == "script" and self._script is not None:
            self.scripts.append((self._script[0], "".join(self._script[1])))
            self._script = None
        elif tag == "style" and self._style is not None:
            self.styles.append("".join(self._style))
            self._style = None

    def close(self):
        super().close()
        if self._script is not None:  # an unterminated <script> still counts
            self.scripts.append((self._script[0], "".join(self._script[1])))
            self._script = None


def scan_markup(text):
    scan = PageScan()
    scan.feed(text)
    scan.close()
    return scan


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def script_hash(text):
    """The CSP hash source for an inline script's exact text, without quotes."""
    return "sha256-" + base64.b64encode(hashlib.sha256(text.encode()).digest()).decode()


def csp(inline_hashes=()):
    sources = ["'self'", *(f"'{digest}'" for digest in sorted(inline_hashes))]
    return CSP_TEMPLATE.format(script_src=" ".join(sources))


def decode_text(data):
    """Return the text of a served text file, or None for binary data."""
    if b"\x00" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def redact_home_paths(text):
    """Rewrite `/Users/<name>/...` and `/home/<name>/...` to `~/...`."""
    return HOME_PREFIX.subn("~", text)


def inject_meta(html, inline_hashes, favicon):
    """Insert the CSP and referrer meta tags and a favicon link after <meta charset>."""
    tags = (
        f'<meta http-equiv="Content-Security-Policy" content="{csp(inline_hashes)}">'
        f'<meta name="referrer" content="{REFERRER_POLICY}">'
        f'<link rel="icon" type="image/svg+xml" href="{favicon}">'
    )
    match = re.search(r"<meta\s+charset\s*=\s*['\"]?utf-8['\"]?\s*/?>", html, re.I)
    if not match:
        raise ValueError("Report page has no <meta charset> to anchor the CSP")
    return html[:match.end()] + tags + html[match.end():]


def publish_report(origin, target, output):
    """Copy one report directory, apply the publication changes, record hashes.

    `sha256` and `bytes` are always those of the file in the research commit, so
    the record stays checkable against it. A changed file also records its
    published hash and size and the reason for each change.
    """
    if any(p.is_symlink() for p in origin.rglob("*")):
        raise ValueError("Public report source must not contain symlinks")
    shutil.copytree(origin, target)
    records = []
    for file in sorted(target.rglob("*")):
        if not file.is_file():
            continue
        source = file.read_bytes()
        record = {
            "path": file.relative_to(output).as_posix(),
            "sha256": sha256(source),
            "bytes": len(source),
        }
        text = decode_text(source)
        changes = []
        if text is not None:
            text, redactions = redact_home_paths(text)
            if redactions:
                changes.append(HOME_REDACTION)
            if file.suffix.lower() in HTML_SUFFIXES:
                scan = scan_markup(text)
                hashes = {script_hash(body) for src, body in scan.scripts if src is None}
                favicon = Path(os.path.relpath(output / FAVICON, file.parent)).as_posix()
                text = inject_meta(text, hashes, favicon)
                changes.append(META_INJECTION)
        if changes:
            published = text.encode("utf-8")
            file.write_bytes(published)
            record.update({
                "published_sha256": sha256(published),
                "published_bytes": len(published),
                "changes": changes,
            })
        records.append(record)
    return records


def external(value):
    """True when a URL has a scheme or a host, as a browser would read it."""
    url = re.sub(r"[\x00-\x20\x7f]", "", value).replace("\\", "/")
    if url.startswith("//"):
        return True
    parsed = urlsplit(url)
    return bool(parsed.scheme or parsed.netloc)


def srcset_urls(value):
    return [part.strip().split()[0] for part in value.split(",") if part.strip()]


def css_problems(css, where):
    problems = []
    for pattern, label in ((CSS_URL, "CSS url()"), (CSS_IMPORT, "CSS @import")):
        for match in pattern.finditer(css):
            if external(match.group(2)):
                problems.append(f"{where}: {label} with a scheme or host: {match.group(2)[:80]}")
    return problems


def js_problems(js, where):
    problems = []
    for match in JS_LOADS.finditer(js):
        if external(match.group(3)):
            problems.append(f"{where}: {match.group(1)}() with a scheme or host: {match.group(3)[:80]}")
    for match in JS_STATIC_IMPORT.finditer(js):
        if external(match.group(2)):
            problems.append(f"{where}: module import with a scheme or host: {match.group(2)[:80]}")
    return problems


def api_problems(text, where):
    return [f"{where}: forbidden API `{name}`" for name in FORBIDDEN_APIS if name in text]


def markup_problems(file, rel, text, output, allowed_inline, require_meta):
    """Problems in one HTML page (require_meta) or SVG image (no scripts at all)."""
    problems = []
    scan = scan_markup(text)
    for tag, attrs in scan.tags:
        for key, value in attrs.items():
            if key.startswith("on"):
                problems.append(f"{rel}: inline event handler {key} on <{tag}>")
            if key in SOURCE_ATTRS + URL_ATTRS and value.strip().lower().startswith("javascript:"):
                problems.append(f"{rel}: javascript: URL in {key} on <{tag}>")
            if key == "style":
                problems.extend(css_problems(value, f"{rel} <{tag} style>"))
        rel_values = attrs.get("rel", "").lower().split()
        for key in SOURCE_ATTRS:
            value = attrs.get(key)
            if tag not in SOURCE_TAGS or value is None or not external(value):
                continue
            if tag == "link" and rel_values == ["canonical"] and value.startswith(SITE_URL):
                continue  # names this site's own address and is never fetched
            problems.append(f"{rel}: <{tag} {key}> with a scheme or host: {value[:80]}")
        for key in URL_ATTRS:
            value = attrs.get(key)
            if value is None:
                continue
            urls = srcset_urls(value) if key in SRCSET_ATTRS else [value]
            if any(external(url) for url in urls):
                problems.append(f"{rel}: {key} on <{tag}> with a scheme or host: {value[:80]}")

    inline_hashes = set()
    for src, body in scan.scripts:
        if src is not None and require_meta:
            resolved = (file.parent / unquote(urlsplit(src).path)).resolve()
            if external(src) or resolved != (output / SITE_SCRIPT).resolve():
                problems.append(f"{rel}: <script src> other than {SITE_SCRIPT}: {src[:80]}")
            continue
        digest = script_hash(body)
        if src is not None or digest not in allowed_inline:
            problems.append(f"{rel}: <script> not in the inline allowlist ({digest})")
        else:
            inline_hashes.add(digest)
            problems.extend(js_problems(body, f"{rel} inline <script>"))
    for style in scan.styles:
        problems.extend(css_problems(style, f"{rel} <style>"))
    problems.extend(api_problems(text, rel))
    if not require_meta:
        return problems

    metas = [(index, attrs) for index, (tag, attrs) in enumerate(scan.tags) if tag == "meta"]
    charset = next((index for index, attrs in metas if "charset" in attrs), None)
    policies = [
        (index, attrs.get("content", "")) for index, attrs in metas
        if attrs.get("http-equiv", "").lower() == "content-security-policy"
    ]
    expected = csp(inline_hashes)
    if len(policies) != 1 or policies[0][1] != expected:
        problems.append(f'{rel}: needs exactly one CSP meta tag with content "{expected}"')
    elif charset is None or policies[0][0] != charset + 1:
        problems.append(f"{rel}: the CSP meta tag must directly follow <meta charset>")
    referrers = [attrs.get("content") for _, attrs in metas if attrs.get("name", "").lower() == "referrer"]
    if referrers != [REFERRER_POLICY]:
        problems.append(f'{rel}: needs one <meta name="referrer" content="{REFERRER_POLICY}">')
    return problems


def check_site(output, inline_scripts=None):
    """Fail unless the built site keeps the shared origin clean.

    Scans every served file after the copy and raises ValueError listing every
    problem found. `inline_scripts` maps a page path to its allowed CSP hashes.
    """
    output = Path(output).resolve()
    if inline_scripts is None:
        inline_scripts = INLINE_SCRIPTS
    problems = []
    for file in sorted(output.rglob("*")):
        if not file.is_file():
            continue
        parts = file.relative_to(output).parts
        rel = "/".join(parts)
        if any(part.startswith(".") for part in parts) and rel not in ALLOWED_DOTFILES:
            problems.append(f"{rel}: hidden file")
        suffix = file.suffix.lower()
        if suffix in SCRIPT_SUFFIXES and rel != SITE_SCRIPT:
            problems.append(f"{rel}: script file other than {SITE_SCRIPT}")
        text = decode_text(file.read_bytes())
        if text is None:
            continue
        if HOME_PATH.search(text):
            problems.append(f"{rel}: contains a /Users/ or /home/ path")
        if suffix in HTML_SUFFIXES:
            allowed = set(inline_scripts.get(rel, ()))
            problems.extend(markup_problems(file, rel, text, output, allowed, require_meta=True))
        elif suffix == ".svg":
            problems.extend(markup_problems(file, rel, text, output, set(), require_meta=False))
        elif suffix == ".css":
            problems.extend(css_problems(text, rel))
        elif suffix in SCRIPT_SUFFIXES:
            problems.extend(js_problems(text, rel))
            problems.extend(api_problems(text, rel))
    if problems:
        raise ValueError(
            "Same-origin gate failed (this site shares kudratsingh.github.io with other sites):\n  "
            + "\n  ".join(problems)
        )


def study(evidence, folder, arms):
    source = evidence / folder
    geometry, criterion = read(source / "geometry.json"), read(source / "criterion.json")
    return {
        "teacher": geometry["teacher"]["final_successes"],
        "rows": [
            {"seed": seed, **{
                f"{arm}_{tag}": geometry[f"seed{seed}_{arm}_{tag}"]["final_successes"]
                for arm in arms for tag in ("final", "best")
            }} for seed in (42, 1042, 2042)
        ],
        "criterion_met": criterion["promising_rule_met"],
        "test_seeds": read(source / "protocol.json")["test_seeds"],
    }


def build(source, output):
    root = Path(__file__).resolve().parents[1]
    project = read(root / "docs/project.json")
    expected = project["source_commit"]
    if not re.fullmatch(r"[0-9a-f]{40}", expected):
        raise ValueError("Research source must be an immutable full commit SHA")
    actual = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual != expected:
        raise ValueError(f"Research checkout differs from declared snapshot: {actual}")
    output = output.resolve()
    if output.exists():
        raise FileExistsError("Use a new output directory; existing sites are preserved")
    output.mkdir(parents=True)
    shutil.copy2(root / "docs/index.html", output / "index.html")
    shutil.copy2(root / "docs/so101.html", output / "so101.html")
    shutil.copytree(root / "docs/assets", output / "assets")
    (output / ".nojekyll").touch()
    evidence = source / "learning/maniskill/evidence"
    copied = []
    for report in project["reports"]:
        for key in ("slug", "directory"):
            if not re.fullmatch(r"[a-z0-9_-]+", report[key]):
                raise ValueError("Invalid report path component")
        origin = evidence / report["directory"]
        if not (origin / "index.html").is_file():
            raise ValueError(f"Missing report: {origin}")
        copied.extend(publish_report(origin, output / "reports" / report["slug"], output))
    changed = sum("changes" in record for record in copied)
    data = dict(project)
    data["retention"] = study(evidence, "actor_retention", ["baseline", "anchored"])
    data["strength"] = study(evidence, "retention_strength", ["lambda10", "lambda25"])
    # A dashboard update must preserve the frozen experiment interpretation.
    if data["strength"]["criterion_met"] or not data["retention"]["criterion_met"]:
        raise ValueError("Unexpected pinned experiment interpretation")
    write(output / "project-data.json", data)
    write(output / "provenance.json", {
        "research_source_commit": actual, "report_files": copied,
        "report_count": len(project["reports"]),
        "reports_unmodified_except": [HOME_REDACTION, META_INJECTION],
        "report_files_changed_for_publication": changed,
        "publication_does_not_merge_research_implementations": True,
    })
    checked = 0
    for page in output.rglob("*.html"):
        parser = LocalLinks()
        parser.feed(page.read_text())
        for href in parser.links:
            target = (page.parent / href).resolve()
            if not target.is_relative_to(output) or not target.exists():
                raise ValueError(f"Broken local link: {page.relative_to(output)} -> {href}")
            checked += 1
    check_site(output)
    print(
        f"Built {len(project['reports'])} reports ({changed} files changed for publication, "
        f"recorded in provenance.json); checked {checked} local HTML links; "
        f"same-origin gate passed; source {actual}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("_site"))
    args = parser.parse_args()
    build(args.source.resolve(), args.output)


if __name__ == "__main__":
    main()
