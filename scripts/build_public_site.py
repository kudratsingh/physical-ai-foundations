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

The gate's pattern checks guard against accidents. They are not what keeps
unreviewed code out: ``check_artifact`` does that. Every served file must be
either hub content whose sha256 is pinned in ``docs/publish-pins.json``, a
report file whose bytes are the git blob at the pinned research commit (plus
the recorded publication changes), or one of the two JSON files the build
writes. Anything else fails the build.
"""

import argparse
import base64
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ElementTree
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

SITE_URL = "https://kudratsingh.github.io/physical-ai-foundations/"
SITE_SCRIPT = "assets/site.js"
CSP_TEMPLATE = (
    "default-src 'none'; script-src {script_src}; style-src 'self' 'unsafe-inline'; "
    "img-src 'self'; media-src 'self'; connect-src 'self'; base-uri 'none'; "
    "object-src 'none'; form-action 'none'"
)
REFERRER_POLICY = "strict-origin-when-cross-origin"
# sha256 of the published bytes of every file the build copies from docs/.
PINS_FILE = "docs/publish-pins.json"
# Hub files the build copies from docs/ (assets/ is copied whole).
HUB_PAGES = ("index.html", "so101.html")
# Files the build writes itself. Both are json.dumps output: valid JSON cannot
# call anything, so it is inert even if a page loads it as a script.
GENERATED = {"project-data.json", "provenance.json"}
EVIDENCE = "learning/maniskill/evidence"
# Tree entries a report may contain: regular and executable files. A symlink
# (120000) or a submodule (160000) fails.
BLOB_MODES = {"100644", "100755"}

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
# Further loads, connections, storage, messaging, navigations and string-to-code
# calls, checked in served JavaScript only (report prose may name them). Many are
# outside what a CSP can block. A string scan cannot catch computed access such
# as self["local" + "Storage"]: site.js is pinned by sha256 in PINS_FILE and the
# inline scripts by their CSP hash, so a change to either needs review.
JS_FORBIDDEN = (
    (re.compile(r"\b(?:Shared)?Worker\b"), "Worker"),
    (re.compile(r"\bsendBeacon\b"), "sendBeacon"),
    (re.compile(r"\bWebSocket\b"), "WebSocket"),
    (re.compile(r"\bEventSource\b"), "EventSource"),
    (re.compile(r"\bXMLHttpRequest\b"), "XMLHttpRequest"),
    (re.compile(r"\bRTCPeerConnection\b"), "RTCPeerConnection"),
    (re.compile(r"\bindexedDB\b"), "indexedDB"),
    (re.compile(r"\bcaches\b"), "caches"),
    (re.compile(r"\bcookieStore\b"), "cookieStore"),
    (re.compile(r"\bnavigator\s*\.\s*storage\b|\bgetDirectory\b"), "navigator.storage"),
    (re.compile(r"\b(?:Broadcast|Message)Channel\b"), "BroadcastChannel or MessageChannel"),
    (re.compile(r"\bopen\s*\(|\bwindow\s*\.\s*open\b"), "window.open"),
    (re.compile(r"(?<![\w$.])(?:top|parent|opener)\s*[.\[]"), "access to another window"),
    (re.compile(r"\blocation\s*(?:=(?!=)|\.\s*(?:assign|replace|href\s*=(?!=)))|['\"`]location['\"`]"),
     "navigation through location"),
    (re.compile(r"\bnavigation\s*\.\s*navigate\b|\b(?:push|replace)State\b"), "history or navigation API"),
    (re.compile(r"\bdocument\s*\.\s*domain\b|['\"`]domain['\"`]"), "document.domain"),
    (re.compile(r"\.constructor\s*\(|\[\s*['\"`]constructor['\"`]\s*\]|\bReflect\s*\.\s*construct\b"),
     "constructor call"),
    (re.compile(r"\bFunction\s*\("), "Function()"),
    # A timer whose first argument is not an inline function may be a string of code.
    (re.compile(r"\bset(?:Timeout|Interval)\s*\(\s*(?!function\b|async\b|\(|[\w$]+\s*=>)"), "string timer"),
    (re.compile(r"\bsetHTMLUnsafe\b|\bcreateContextualFragment\b|\bparseFromString\b|\bsrcdoc\b"),
     "HTML parsing from a string"),
    (re.compile(r"\bcreateElement\s*\(\s*['\"`]script"), "script element creation"),
    (re.compile(r"\bimport\s*\(|\bimportScripts\b"), "dynamic import"),
    (re.compile(r"(?:^|[;\s])(?:import|export)\s*[\w{*'\"]|\bfrom\s*['\"]", re.M), "module import"),
)
# Elements whose src/href makes the browser load something. `<a href>` is a
# navigation the visitor chooses, so external links stay allowed.
SOURCE_TAGS = {
    "script", "link", "iframe", "frame", "object", "embed", "img", "video", "audio",
    "source", "track", "image", "use", "feimage", "input",
    # SVG elements that load from href or xlink:href (SVG 1.1 and 2).
    "lineargradient", "radialgradient", "pattern", "filter", "textpath", "mpath", "cursor",
    "font-face-uri", "tref", "altglyph", "glyphref", "color-profile",
}
SOURCE_ATTRS = ("src", "href")
# SVG presentation attributes whose value is CSS that may hold url(). Every
# other attribute is still searched for url().
CSS_ATTRS = {
    "style", "fill", "stroke", "mask", "clip-path", "filter", "marker", "marker-start",
    "marker-mid", "marker-end", "cursor", "color-profile",
}
# Elements whose content Python's HTMLParser may read as raw text. Inside SVG or
# MathML a browser parses them as markup, and a breakout tag such as <p> then
# returns to HTML, so markup that Python treats as text would take effect.
RAW_TEXT_TAGS = {
    "script", "style", "title", "textarea", "xmp", "iframe", "noembed", "noframes",
    "plaintext", "noscript",
}
FOREIGN_TAGS = {"svg", "math"}
# Elements whose attributes load or set policy, where a duplicate or a
# namespaced attribute could make this gate and a browser read different values.
STRICT_ATTR_TAGS = {"script", "link", "meta", "base"}
# Attributes that load from or send to a URL on any element.
URL_ATTRS = ("poster", "data", "action", "formaction", "srcset", "imagesrcset", "ping", "background")
SRCSET_ATTRS = {"srcset", "imagesrcset"}
# Markup the gate cannot vouch for: <base> redirects relative URLs (and comes
# before the CSP can forbid it), srcdoc carries a whole document, <noscript>
# hides the CSP from a scripting browser, and SVG animation can set an href.
FORBIDDEN_TAGS = {
    "base", "noscript", "template", "foreignobject", "set", "animate", "animatemotion",
    "animatetransform", "handler", "listener",
}
FORBIDDEN_ATTRS = {"srcdoc"}
SCRIPT_SUFFIXES = {".js", ".mjs", ".cjs"}
# Every suffix the real build serves. GitHub Pages picks the Content-Type from
# the suffix, so anything else (.xhtml, .xml, .shtml, ...) could be a document
# that runs script, and fails the gate. Pages sends no X-Content-Type-Options:
# nosniff, so a page that names any of these files in <script src> would run it
# as a script. That is why only pinned or research-commit bytes can be served
# (check_artifact) and only site.js and hash-pinned inline scripts may appear.
TEXT_SUFFIXES = {".html", ".css", ".js", ".json", ".jsonl", ".md", ".py", ".svg"}
BINARY_MAGIC = {".png": (0, b"\x89PNG\r\n\x1a\n"), ".mp4": (4, b"ftyp"), ".gz": (0, b"\x1f\x8b")}
ALLOWED_DOTFILES = {".nojekyll"}
SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
HOME_PATH = re.compile(r"[/\\](?:users|home)[/\\]", re.I)
HOME_PATH_BYTES = re.compile(rb"[/\\](?:users|home)[/\\]|%2f(?:users|home)%2f", re.I)
JSON_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")
# An absolute macOS or Linux home directory, `/Users/<name>` or `/home/<name>`,
# not preceded by a path character (`a/home/b` is left for the gate to reject).
HOME_PREFIX = re.compile(r"(?<![\w.~/\\:-])/(?:Users|home)/[^/\s\"'<>\\]+(?=/|[\s\"'<>]|$)", re.I)
CSS_ESCAPE = re.compile(r"\\(?:([0-9a-fA-F]{1,6})\s?|(.))", re.S)
CSS_URL = re.compile(r"url\(\s*(['\"]?)(.*?)\1\s*\)", re.I | re.S)
CSS_STRING = re.compile(r"(['\"])(.*?)\1", re.S)
URL_LIKE = re.compile(r"^(?:[a-z][a-z0-9+.-]*:)?//|^(?:data|https?|ftp|file|javascript):", re.I)
JS_FETCH = re.compile(r"\bfetch\b")
JS_LITERAL_FETCH = re.compile(r"\bfetch\(\s*(['\"])([^'\"`\\]*)\1\s*[,)]")
# A <script> start tag in the raw text, with any namespace prefix (HTMLParser
# allows any character in a tag name except these).
SCRIPT_TAG = re.compile(r"<(?:[a-z][^\t\n\r\f />\x00]*:)?script(?=[\s/>])", re.I)
# Characters a browser drops or rewrites in a URL but pathlib keeps; `%` because
# a browser and unquote() decode escapes differently.
URL_SPECIAL = re.compile(r"[\\%\x00-\x20\x7f]")
# Comment and marked-section forms that Python's HTMLParser (3.12, 3.13) reads
# differently from a browser: `<!-->` closes at once in a browser but hides the
# markup after it from Python.
COMMENT_DIFFERENTIAL = re.compile(r"<!---?>|--!>|<!\[", re.I)
DOCUMENT_START = r"(?i:<!doctype html>\s*(?:<html(?:\s[^<>]*)?>\s*)?(?:<head(?:\s[^<>]*)?>\s*)?)"
CHARSET = r"(?i:<meta\s+charset\s*=\s*(['\"]?)utf-8\1\s*/?>)"
PAGE_START = re.compile(r"\A" + DOCUMENT_START + CHARSET)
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


def local_name(name):
    """`s:script` -> `script`, so a namespace prefix cannot hide an element or attribute."""
    return name.rpartition(":")[2].lower()


def first_values(pairs):
    """Attribute lookups as a browser does them: the first occurrence wins."""
    values = {}
    for key, value in pairs:
        values.setdefault(key, value)
    return values


class PageScan(HTMLParser):
    """Collect the elements, scripts and styles of one HTML document.

    Tag and attribute names are reduced to their local name (see local_name);
    `raw` keeps the names as written, for the checks that need them.
    """

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tags = []  # (tag, [(attribute, value), ...]) in document order
        self.raw = []  # (tag as written, [attribute as written, ...]), parallel to tags
        self.scripts = []  # (src or None, inline text, has href or xlink:href)
        self.styles = []
        # Raw-text elements opened after the first <svg> or <math>. The nesting
        # this parser sees can differ from a browser's (a browser leaves foreign
        # content on a breakout tag but ignores some end tags), so everything
        # after the first one counts.
        self.raw_text_after_foreign = []
        self._foreign = False
        self._script = None
        self._style = None

    def handle_starttag(self, tag, attrs):
        raw_tag, tag = tag, local_name(tag)
        pairs = [(local_name(key), value or "") for key, value in attrs]
        self.tags.append((tag, pairs))
        self.raw.append((raw_tag, [key for key, value in attrs]))
        if self._foreign and tag in RAW_TEXT_TAGS:
            self.raw_text_after_foreign.append(tag)
        if tag in FOREIGN_TAGS:
            self._foreign = True
        if tag == "script":
            self._script = (first_values(pairs).get("src"), [], "href" in dict(pairs))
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
        tag = local_name(tag)
        if tag == "script" and self._script is not None:
            self.scripts.append((self._script[0], "".join(self._script[1]), self._script[2]))
            self._script = None
        elif tag == "style" and self._style is not None:
            self.styles.append("".join(self._style))
            self._style = None

    def close(self):
        super().close()
        if self._script is not None:  # an unterminated <script> still counts
            self.scripts.append((self._script[0], "".join(self._script[1]), self._script[2]))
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


def policy_tags(inline_hashes=()):
    """The CSP and referrer meta tags every page must carry right after <meta charset>."""
    return (
        f'<meta http-equiv="Content-Security-Policy" content="{csp(inline_hashes)}">'
        f'<meta name="referrer" content="{REFERRER_POLICY}">'
    )


def decode_text(data):
    """Return the text of a served text file, or None if it is not UTF-8 without NUL bytes."""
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
    """Insert the CSP and referrer meta tags and a favicon link after <meta charset>.

    Only at the very start of the page: a meta CSP outside <head> is ignored.
    """
    match = PAGE_START.match(html)
    if not match:
        raise ValueError(
            'Report page must begin with <!doctype html>, optional <html> and <head>, then <meta charset="utf-8">'
        )
    tags = policy_tags(inline_hashes) + f'<link rel="icon" type="image/svg+xml" href="{favicon}">'
    return html[:match.end()] + tags + html[match.end():]


def publish_report(origin, target, output, snapshot):
    """Copy one report directory, apply the publication changes, record hashes.

    `snapshot` is snapshot_tree() for this report's directory at the research
    commit. Every copied file must be a regular blob there with exactly these
    bytes, and every blob there must be copied, so nothing from outside the
    commit (an untracked file, a symlink target, a checkout-time conversion) can
    be published. `sha256` and `bytes` are those of the file in the research
    commit. A changed file also records its published hash and size and the
    reason for each change.
    """
    if origin.is_symlink() or any(p.is_symlink() for p in origin.rglob("*")):
        raise ValueError("Public report source must not contain symlinks")
    object_format, tree = snapshot
    shutil.copytree(origin, target)
    records = []
    copied = set()
    for file in sorted(target.rglob("*")):
        if not file.is_file():
            continue
        source = file.read_bytes()
        name = file.relative_to(target).as_posix()
        entry = tree.get(name)
        if entry is None or entry[0] not in BLOB_MODES or entry[1] != "blob":
            raise ValueError(f"{origin / name}: not a regular file in the research commit")
        if git_blob_id(source, object_format) != entry[2]:
            raise ValueError(f"{origin / name}: bytes differ from the blob in the research commit")
        copied.add(name)
        record = {
            "path": file.relative_to(output).as_posix(),
            "sha256": sha256(source),
            "bytes": len(source),
        }
        changes = []
        suffix = file.suffix.lower()
        if suffix in TEXT_SUFFIXES:  # anything else is left for the gate to accept or reject
            text = decode_text(source)
            if text is None:
                raise ValueError(f"{record['path']}: text file is not UTF-8 or contains a NUL byte")
            text, redactions = redact_home_paths(text)
            if redactions:
                changes.append(HOME_REDACTION)
            if suffix == ".html":
                scan = scan_markup(text)
                hashes = {script_hash(body) for src, body, href in scan.scripts if src is None and not href}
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
    missing = sorted(set(tree) - copied)
    if missing:
        raise ValueError(f"{origin}: files in the research commit missing from the checkout: {missing[:5]}")
    return records


def git_blob_id(data, object_format):
    """The id git gives a blob with these bytes (sha1 or sha256 repositories)."""
    return hashlib.new(object_format, b"blob %d\0" % len(data) + data).hexdigest()


def snapshot_tree(source, commit, directory):
    """Every tree entry under `directory` at `commit`, keyed by path relative to it.

    Returns (object format, {path: (mode, type, object id)}). Reads trees only,
    so it works in a sparse, blob-filtered checkout.
    """
    object_format = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "--show-object-format"], text=True
    ).strip()
    listing = subprocess.check_output(
        ["git", "-C", str(source), "ls-tree", "-r", "-z", "--full-tree", commit, "--", directory]
    )
    entries = {}
    prefix = directory.rstrip("/") + "/"
    for item in listing.split(b"\0"):
        if not item:
            continue
        meta, _, path = item.partition(b"\t")
        mode, kind, oid = meta.decode().split()
        path = path.decode("utf-8", "surrogateescape")
        entries[path[len(prefix):] if path.startswith(prefix) else path] = (mode, kind, oid)
    return object_format, entries


def squash(value):
    """A URL as a browser reads its scheme: controls and spaces removed, `\\` as `/`."""
    return re.sub(r"[\x00-\x20\x7f]", "", value).replace("\\", "/")


def external(value):
    """True when a URL has a scheme or a host, as a browser would read it."""
    url = squash(value)
    if url.startswith("//"):
        return True
    parsed = urlsplit(url)
    return bool(parsed.scheme or parsed.netloc)


def script_url(value):
    """javascript:, vbscript: and data: URLs, which run or carry a document."""
    return squash(value).lower().startswith(("javascript:", "vbscript:", "data:"))


def srcset_urls(value):
    return [part.strip().split()[0] for part in value.split(",") if part.strip()]


def css_unescape(match):
    if match.group(1) is None:
        return match.group(2)
    code = int(match.group(1), 16)
    return chr(code) if 0 < code <= 0x10FFFF and not 0xD800 <= code <= 0xDFFF else "�"


def strip_css_comments(css):
    """Remove /* ... */ comments as a CSS tokenizer does.

    A `/*` inside a string or after a backslash does not start a comment.
    """
    out = []
    i, n, quote = 0, len(css), None
    while i < n:
        char = css[i]
        if char == "\\":
            out.append(css[i:i + 2])
            i += 2
            continue
        if quote:
            if char in (quote, "\n"):  # a newline ends an unterminated string
                quote = None
        elif char in "\"'":
            quote = char
        elif css.startswith("/*", i):
            end = css.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
        out.append(char)
        i += 1
    return "".join(out)


def css_problems(css, where, strings=True):
    """url() values and, when `strings`, quoted URLs (@import, image-set) with a scheme or host.

    Checked with comments removed as a browser removes them, and also with the
    comments left in, so a tokenizer disagreement can only cause a false alarm.
    """
    problems = []
    for text in dict.fromkeys((strip_css_comments(css), css)):
        text = CSS_ESCAPE.sub(css_unescape, text)
        for match in CSS_URL.finditer(text):
            if external(match.group(2)):
                problems.append(f"{where}: CSS url() with a scheme or host: {match.group(2)[:80]}")
        if not strings:
            continue
        for match in CSS_STRING.finditer(text):
            if URL_LIKE.match(squash(match.group(2))):
                problems.append(
                    f"{where}: CSS string URL (@import, image-set) with a scheme or host: {match.group(2)[:80]}"
                )
    return list(dict.fromkeys(problems))


def js_problems(js, where):
    problems = []
    for match in JS_FETCH.finditer(js):
        call = JS_LITERAL_FETCH.match(js, match.start())
        if call is None:
            problems.append(f"{where}: fetch() whose argument is not a plain string literal: "
                            f"{js[match.start():match.start() + 60]!r}")
        elif external(call.group(2)):
            problems.append(f"{where}: fetch() with a scheme or host: {call.group(2)[:80]}")
    for pattern, label in JS_FORBIDDEN:
        if pattern.search(js):
            problems.append(f"{where}: forbidden in served JavaScript: {label}")
    return problems


def api_problems(text, where):
    return [f"{where}: forbidden API `{name}`" for name in FORBIDDEN_APIS if name in text]


def tag_problems(rel, tags, svg=False):
    """Element-level problems shared by HTML pages and SVG images.

    In an SVG image (`svg`), href on any element other than <a> loads something.
    """
    problems = []
    for tag, pairs in tags:
        attrs = first_values(pairs)
        if tag in FORBIDDEN_TAGS:
            problems.append(f"{rel}: <{tag}> is not allowed")
        rel_values = attrs.get("rel", "").lower().split()
        loads = tag in SOURCE_TAGS or (svg and tag != "a")
        for key, value in pairs:
            if key in FORBIDDEN_ATTRS:
                problems.append(f"{rel}: {key} attribute on <{tag}> is not allowed")
            if key.startswith("on"):
                problems.append(f"{rel}: inline event handler {key} on <{tag}>")
            if key in SOURCE_ATTRS + URL_ATTRS and script_url(value):
                problems.append(f"{rel}: javascript: URL or data: URL in {key} on <{tag}>")
            if key in CSS_ATTRS or key.startswith("marker"):
                problems.extend(css_problems(value, f"{rel} <{tag} {key}>"))
            elif "url" in value.lower() or "\\" in value:
                problems.extend(css_problems(value, f"{rel} <{tag} {key}>", strings=False))
            if key in SOURCE_ATTRS and loads and external(value):
                if tag == "link" and key == "href" and rel_values == ["canonical"] and value.startswith(SITE_URL):
                    continue  # names this site's own address and is never fetched
                problems.append(f"{rel}: <{tag} {key}> with a scheme or host: {value[:80]}")
            if key in URL_ATTRS:
                urls = srcset_urls(value) if key in SRCSET_ATTRS else [value]
                if any(external(url) for url in urls):
                    problems.append(f"{rel}: {key} on <{tag}> with a scheme or host: {value[:80]}")
    return problems


def script_src_problem(file, rel, src, output):
    """Why `src` may load something other than this site's assets/site.js, or None.

    Resolved both as a browser resolves the URL from the page's address and as
    a path in the output, and both must name assets/site.js.
    """
    if URL_SPECIAL.search(src):
        return "a backslash, percent sign, space or control character"
    if external(src):
        return "a scheme or host"
    url = urlsplit(urljoin(SITE_URL + rel, src))
    if f"{url.scheme}://{url.netloc}{url.path}" != SITE_URL + SITE_SCRIPT:
        return f"it resolves to {url.path} on the shared origin"
    if (file.parent / urlsplit(src).path).resolve() != (output / SITE_SCRIPT).resolve():
        return "it names another file in the output"
    return None


def markup_problems(rel, scan):
    """Markup that this parser and a browser could read differently."""
    problems = []
    for (tag, pairs), (raw_tag, raw_keys) in zip(scan.tags, scan.raw):
        if ":" in raw_tag:
            problems.append(f"{rel}: namespaced element <{raw_tag[:40]}> (a browser does not read it as <{tag}>)")
        if tag in STRICT_ATTR_TAGS:
            keys = [key for key, value in pairs]
            if len(set(keys)) != len(keys):
                problems.append(f"{rel}: duplicate attribute on <{tag}>")
            if any(":" in key for key in raw_keys):
                problems.append(f"{rel}: namespaced attribute on <{tag}>")
        if tag == "script" and "href" in dict(pairs):
            problems.append(f"{rel}: href or xlink:href on <script> (an SVG script loads from it)")
    if scan.raw_text_after_foreign:
        names = ", ".join(f"<{tag}>" for tag in dict.fromkeys(scan.raw_text_after_foreign))
        problems.append(
            f"{rel}: {names} after an inline <svg> or <math> (a browser may parse its content as markup)"
        )
    return problems


def html_problems(file, rel, text, output, allowed_inline):
    """Problems in one HTML page."""
    problems = []
    if COMMENT_DIFFERENTIAL.search(text):
        problems.append(f"{rel}: <!-->, <!--->, --!> or <![ (read differently by browsers and this gate)")
    scan = scan_markup(text)
    problems.extend(tag_problems(rel, scan.tags))
    problems.extend(markup_problems(rel, scan))
    if len(SCRIPT_TAG.findall(text)) != len(scan.scripts):
        problems.append(f"{rel}: the raw text has more <script> tags than the parsed page")

    inline_hashes = set()
    for src, body, href in scan.scripts:
        if src is not None:
            reason = script_src_problem(file, rel, src, output)
            if reason:
                problems.append(f"{rel}: <script src> other than {SITE_SCRIPT} ({reason}): {src[:80]}")
            continue
        if href:  # a load, not an inline script; markup_problems reports it
            continue
        digest = script_hash(body)
        if digest not in allowed_inline:
            problems.append(f"{rel}: <script> not in the inline allowlist ({digest})")
        else:
            inline_hashes.add(digest)
            problems.extend(js_problems(body, f"{rel} inline <script>"))
    for style in scan.styles:
        problems.extend(css_problems(style, f"{rel} <style>"))
    problems.extend(api_problems(text, rel))

    metas = [first_values(pairs) for tag, pairs in scan.tags if tag == "meta"]
    equivs = [attrs["http-equiv"].lower() for attrs in metas if "http-equiv" in attrs]
    if any(equiv != "content-security-policy" for equiv in equivs):
        problems.append(f"{rel}: <meta http-equiv> other than the CSP (refresh and the like are not allowed)")
    policies = [
        attrs.get("content", "") for attrs in metas
        if attrs.get("http-equiv", "").lower() == "content-security-policy"
    ]
    expected = csp(inline_hashes)
    if policies != [expected]:
        problems.append(f'{rel}: needs exactly one CSP meta tag with content "{expected}"')
    referrers = [attrs.get("content") for attrs in metas if attrs.get("name", "").lower() == "referrer"]
    if referrers != [REFERRER_POLICY]:
        problems.append(f'{rel}: needs one <meta name="referrer" content="{REFERRER_POLICY}">')
    start = re.compile(PAGE_START.pattern + r"\s*" + re.escape(policy_tags(inline_hashes)).replace(
        re.escape("><"), r">\s*<"))
    if not start.match(text):
        problems.append(
            f'{rel}: must begin with <!doctype html>, optional <html> and <head>, <meta charset="utf-8">, '
            "then the CSP meta tag and the referrer meta tag, with nothing else before them "
            "(a meta CSP outside <head> is ignored)"
        )
    return problems


def svg_problems(rel, text):
    """Problems in one SVG image, parsed as the XML a browser reads it as.

    A top-level SVG document has no CSP, so it may hold only SVG elements, with
    no script, embedded HTML, animation of links, DTD or processing instruction.
    """
    problems = []
    body = re.sub(r"\A﻿?<\?xml\s[^<>?]*\?>", "", text)
    if re.search(r"<!(?:doctype|entity)|<\?", body, re.I):
        problems.append(f"{rel}: DOCTYPE, ENTITY or processing instruction in an SVG image")
        return problems
    try:
        root = ElementTree.fromstring(text.encode("utf-8"))
    except ElementTree.ParseError as error:
        return problems + [f"{rel}: not well-formed SVG ({error})"]
    tags = []
    for element in root.iter():
        namespace, _, name = element.tag.rpartition("}")
        if namespace[1:] != SVG_NS:
            problems.append(f"{rel}: element outside the SVG namespace: {element.tag[:80]}")
        name = name.lower()
        pairs = []
        for key, value in element.attrib.items():
            attribute_ns, _, attribute = key.rpartition("}")
            if attribute_ns[1:] not in ("", XLINK_NS):
                problems.append(f"{rel}: attribute in another namespace on <{name}>: {key[:80]}")
            pairs.append((attribute.lower(), value))
        tags.append((name, pairs))
        if name == "script":
            problems.append(f"{rel}: <script> in an SVG image")
        elif name == "style":
            problems.extend(css_problems("".join(element.itertext()), f"{rel} <style>"))
    problems.extend(tag_problems(rel, tags, svg=True))
    problems.extend(api_problems(text, rel))
    return problems


def gzip_problems(file, rel):
    """Home paths inside a served .gz file, read in chunks."""
    try:
        with gzip.open(file, "rb") as stream:
            tail = b""
            while chunk := stream.read(1 << 20):
                window = tail + chunk
                if HOME_PATH_BYTES.search(window):
                    return [f"{rel}: contains a /Users/ or /home/ path (inside the gzip data)"]
                tail = window[-16:]
    except (OSError, EOFError) as error:
        return [f"{rel}: not a readable gzip file ({error})"]
    return []


def check_site(output, inline_scripts=None):
    """Fail unless the built site keeps the shared origin clean.

    Scans every served file after the copy and raises ValueError listing every
    problem found. `inline_scripts` maps a page path to its allowed CSP hashes.
    What a file is follows from its suffix, as it does for the browser: only the
    suffixes the build produces are allowed, and a text suffix must hold UTF-8.
    """
    output = Path(output).resolve()
    if inline_scripts is None:
        inline_scripts = INLINE_SCRIPTS
    problems = []
    for file in sorted(output.rglob("*")):
        rel = file.relative_to(output).as_posix()
        if file.is_symlink():
            problems.append(f"{rel}: symlink")
            continue
        if not file.is_file():
            continue
        data = file.read_bytes()
        if rel in ALLOWED_DOTFILES:
            if data:
                problems.append(f"{rel}: must be empty")
            continue
        if any(part.startswith(".") for part in rel.split("/")):
            problems.append(f"{rel}: hidden file")
        suffix = file.suffix.lower()
        if suffix in SCRIPT_SUFFIXES and rel != SITE_SCRIPT:
            problems.append(f"{rel}: script file other than {SITE_SCRIPT}")
        if suffix in BINARY_MAGIC:
            offset, magic = BINARY_MAGIC[suffix]
            if data[offset:offset + len(magic)] != magic:
                problems.append(f"{rel}: content is not a {suffix} file")
            elif suffix == ".gz":
                problems.extend(gzip_problems(file, rel))
            elif HOME_PATH_BYTES.search(data):
                problems.append(f"{rel}: contains a /Users/ or /home/ path (in the binary data)")
            continue
        if suffix not in TEXT_SUFFIXES:
            problems.append(f"{rel}: suffix {suffix or '(none)'} is not one this site serves")
            continue
        text = decode_text(data)
        if text is None:
            problems.append(f"{rel}: text file is not UTF-8 or contains a NUL byte")
            continue
        decoded = JSON_ESCAPE.sub(lambda match: chr(int(match.group(1), 16)), unescape(text))
        if any(HOME_PATH.search(form) for form in (text, unquote(text), decoded)):
            problems.append(f"{rel}: contains a /Users/ or /home/ path")
        if suffix == ".html":
            allowed = set(inline_scripts.get(rel, ()))
            problems.extend(html_problems(file, rel, text, output, allowed))
        elif suffix == ".svg":
            problems.extend(svg_problems(rel, text))
        elif suffix == ".css":
            problems.extend(css_problems(text, rel))
        elif suffix == ".js":
            problems.extend(js_problems(text, rel))
            problems.extend(api_problems(text, rel))
    if problems:
        raise ValueError(
            "Same-origin gate failed (this site shares kudratsingh.github.io with other sites):\n  "
            + "\n  ".join(problems)
        )


def load_pins(path):
    """{served path: sha256 of the published bytes} from PINS_FILE."""
    pins = read(path)["sha256"]
    for rel, digest in pins.items():
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or rel.startswith(("/", "reports/")) or ".." in rel.split("/"):
            raise ValueError(f"{PINS_FILE}: bad pin {rel!r}")
    return pins


def check_artifact(output, records, pins):
    """Fail unless every served file is accounted for.

    Each file must be one of: `.nojekyll` (empty), a file the build writes
    (GENERATED, valid JSON), a report file recorded in `records` with exactly
    its recorded published bytes, or hub content whose sha256 equals its pin.
    A pinned or recorded file that is not served also fails, so both lists stay exact.
    """
    output = Path(output).resolve()
    reports = {}
    for record in records:
        if not record["path"].startswith("reports/"):
            raise ValueError(f"report record outside reports/: {record['path']}")
        reports[record["path"]] = record.get("published_sha256", record["sha256"])
    problems = []
    served = set()
    for file in sorted(output.rglob("*")):
        rel = file.relative_to(output).as_posix()
        if file.is_dir() and not file.is_symlink():
            continue
        served.add(rel)
        if file.is_symlink() or not file.is_file():
            problems.append(f"{rel}: not a regular file")
            continue
        data = file.read_bytes()
        digest = sha256(data)
        if rel in ALLOWED_DOTFILES:
            if data:
                problems.append(f"{rel}: must be empty")
        elif rel in GENERATED:
            try:
                json.loads(data.decode("utf-8"))
            except ValueError:
                problems.append(f"{rel}: file written by the build is not valid JSON")
        elif rel in reports:
            if digest != reports[rel]:
                problems.append(f"{rel}: bytes differ from those recorded in provenance.json")
        elif rel in pins:
            if digest != pins[rel]:
                problems.append(
                    f"{rel}: sha256 {digest} does not match its pin in {PINS_FILE}. Review the change, "
                    "then update the pin in the same pull request."
                )
        else:
            problems.append(
                f"{rel}: neither pinned hub content nor a report file from the research commit. If it is new "
                f"hub content, review it and add its sha256 ({digest}) to {PINS_FILE} in the same pull request."
            )
    for rel in sorted(set(pins) - served):
        problems.append(f"{rel}: pinned in {PINS_FILE} but not served; remove the pin")
    for rel in sorted(set(reports) - served):
        problems.append(f"{rel}: recorded in provenance.json but not served")
    if problems:
        raise ValueError("Publication check failed:\n  " + "\n  ".join(problems))


def report_origin(source, directory, evidence=EVIDENCE):
    """The report directory in the research checkout, with no symlink on the way to it."""
    origin = Path(source) / evidence / directory
    # resolve() follows every symlink, so any symlinked component changes the path.
    if origin.resolve() != Path(source).resolve() / evidence / directory:
        raise ValueError(f"Report path leaves the research checkout or passes a symlink: {origin}")
    return origin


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
    pins = load_pins(root / PINS_FILE)
    output.mkdir(parents=True)
    for name in HUB_PAGES:
        shutil.copy2(root / "docs" / name, output / name)
    shutil.copytree(root / "docs/assets", output / "assets")
    (output / ".nojekyll").touch()
    evidence = source / EVIDENCE
    copied = []
    for report in project["reports"]:
        for key in ("slug", "directory"):
            if not re.fullmatch(r"[a-z0-9_-]+", report[key]):
                raise ValueError("Invalid report path component")
        origin = report_origin(source, report["directory"])
        if not (origin / "index.html").is_file():
            raise ValueError(f"Missing report: {origin}")
        snapshot = snapshot_tree(source, expected, f"{EVIDENCE}/{report['directory']}")
        copied.extend(publish_report(origin, output / "reports" / report["slug"], output, snapshot))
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
    check_artifact(output, copied, pins)
    check_site(output)
    print(
        f"Built {len(project['reports'])} reports ({changed} files changed for publication, "
        f"recorded in provenance.json); checked {checked} local HTML links; "
        f"{len(pins)} hub files match their pins; every report file matches the research commit; "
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
