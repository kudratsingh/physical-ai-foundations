# Maintaining the public project view

The landing README, current-state page and experiment ledger describe the code integrated on main and its historical experimental snapshots.
Keep current integration status and original experiment provenance distinct. Updating this documentation is not authorization to merge the research
stack, change a scientific protocol, or rerun training.

## Public report hub

[The hub](https://kudratsingh.github.io/physical-ai-foundations/) is deployed by
`.github/workflows/pages.yml`. Main owns the landing page and publication code.
A separate checkout supplies report assets from the **full immutable commit SHA**
in `docs/project.json`, currently `4d2dbdaa09e48a74a05857e38212fdc0685360d9`.
No simulator or learning dependencies run during publication.

The build copies 12 existing report directories unchanged except for two
recorded publication changes: absolute home-directory paths are rewritten to
`~`, and each report page gets Content-Security-Policy and referrer meta tags and
a favicon link. `provenance.json` records every copied file's SHA-256 as in the
research commit, and for each changed file also its published SHA-256 and the
reason. Every copied file must be byte-for-byte the git blob at the research
commit, and every blob in a published report directory must be copied. Summary
counts are read from the committed geometry/criterion files. It verifies the
source commit and all local HTML links. The workflow never alters the historical evidence in Git: the published
copies differ from it only as `provenance.json` records. Publication and code integration
are independently tracked.

To preview locally, use an exact checkout of the declared research commit:

```bash
# From the main/documentation checkout; the repository must contain this commit.
git worktree add --detach ../physical-ai-report-source 4d2dbdaa09e48a74a05857e38212fdc0685360d9
python3 scripts/build_public_site.py --source ../physical-ai-report-source --output _site
python3 -m http.server 8780 --bind 127.0.0.1 --directory _site
```

Open http://localhost:8780. The builder requires a new output directory to avoid
silently mixing old/new reports. Use a different output path for another build.
`_site/`, `.public-source/` and local environments are ignored by Git.

The files the build copies from main (`docs/index.html`, `docs/so101.html` and
everything in `docs/assets/`) are pinned by SHA-256 in `docs/publish-pins.json`.
After you change one of them, review the change and update its pin in the same
pull request. The build error and `tests/test_build_public_site.py` print the new
hash. A new hub file needs a new pin, and a removed file needs its pin removed.

Pull requests build and validate a Pages artifact without deployment. After a
documentation change merges into main, the build publishes with GitHub Pages.
The deploy job has Pages/OIDC permissions; report-building jobs only read code.
The repository homepage points to the deployed hub.

## Same-origin safety

The hub shares `https://kudratsingh.github.io` with the owner's other sites. A
script it serves counts as `'self'` there and can reach the origin's storage.
The build therefore fails unless every served file is accounted for:

- hub files from main match their pins in `docs/publish-pins.json`;
- report files are the blobs of the pinned research commit, changed only as
  `provenance.json` records (home paths rewritten, CSP, referrer and favicon
  tags added);
- the only other files are an empty `.nojekyll` and `project-data.json` and
  `provenance.json`, which the build writes as JSON.

After that, a pattern gate (`check_site`) rejects third-party loads, scripts
other than `assets/site.js` and the hash-pinned inline report scripts, storage,
messaging and string-to-code APIs, inline handlers, markup that Python's HTML
parser reads differently from a browser, and local home paths. Each page also
carries a CSP meta tag.

What this covers: accidental third-party loads, unreviewed script changes, and
local paths. It also covers files from outside the research commit. What it
does not cover: someone who can commit to main. They could edit the gate itself.
That risk is handled by other controls. Only the owner has push access, the
`github-pages` environment needs the owner's approval for every deploy, and each
page has its own CSP.

GitHub Pages cannot send response headers. There is no
`X-Content-Type-Options: nosniff`, so a page on the origin that names a served
`.json`, `.jsonl`, `.py`, `.md` or `.css` file in `<script src>` would run it as
a script. There is no `frame-ancestors` either, and a meta CSP cannot set it, so
the pages can be framed. The remaining risk is a research file that is also
valid JavaScript. To run, it would need a page on the origin that loads it as a
script. None of this hub's pages can do that: the gate allows only `site.js`
and pinned inline scripts. The research files at the pinned commit are
ordinary data and code. Review new evidence with this in mind when the snapshot
changes.

## Updating the snapshot

1. Verify the live default branch, PR states and the new evidence commit.
2. Update `docs/project.json` with a full commit SHA and explicit report paths.
   The commit must already be on main (an ancestor of `origin/main`), or the
   Pages build fails.
3. Reconcile the README, CURRENT_STATE and EXPERIMENTS pages with actual outcomes.
   Keep primary finals, validation-selected results, test reset lists, and
   historical reproducibility caveats separate.
4. Build the hub. Review study switching, selected-checkpoint columns, report
   search, native videos, narrow-screen layout and all local links. A new or
   edited inline report script fails the build's same-origin gate until it is
   reviewed and its CSP hash is added to `INLINE_SCRIPTS` in
   `scripts/build_public_site.py`. Report files are checked against the new
   commit's blobs automatically. The pattern gate is the check on their
   content, so read any new report script, stylesheet or SVG before merging.
5. Open a documentation PR, require passing checks, and publish through main.
   Verify the live page, reports, data and deployment before claiming completion.

The repository description/topics should describe implemented project scope.
Never present green CI as policy-quality evidence, a historical “next” task as
current work, or an unmerged implementation as part of main. Do not update
frozen report text merely to make the project sound more successful.

## Current provenance boundaries

The latest research snapshot is PR #19. Its preceding experiments are historical
comparisons with their own reset lists and checkpoints. The theory worksheet
in PR #13 is a separate branch at `52701c2b1f5108060810e9c6f6b41311b88343b7`
and is not included in the PR #19 implementation tree. Full training checkpoints
and demonstration data remain local, not part of the static site or public Git.
