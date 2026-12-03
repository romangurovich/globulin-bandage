"""Generate the standalone GitHub Pages copy of the explainer.

explainer.html is authored for Claude's Artifact runtime, which wraps the file in its own
document skeleton, so the source deliberately carries no <!doctype>, <html>, <head> or
<body> tags. Served raw by GitHub Pages that would land in quirks mode with no viewport
meta, which renders at desktop width on a phone.

So this wraps the same source in a minimal standards-mode document that reproduces what
the Artifact skeleton provides: a charset, a viewport with viewport-fit=cover, zero body
margin, and the safe-area padding on :root that the hero's negative top margin assumes.

explainer.html stays the single source of truth. Run this after editing it:

    python3 build_page.py

Writes docs/index.html, which is what Pages serves.
"""

from __future__ import annotations

import pathlib
import sys

SRC = pathlib.Path("explainer.html")
OUT = pathlib.Path("docs/index.html")
SPLIT = '<div class="wrap">'

SKELETON = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<style>
  :root {{
    color-scheme: light;
    padding-top: env(safe-area-inset-top, 0px);
    padding-bottom: env(safe-area-inset-bottom, 0px);
  }}
  body {{ margin: 0; font: 14px system-ui, -apple-system, sans-serif; }}
  img {{ max-width: 100%; }}
  [hidden] {{ display: none !important; }}
</style>
{head}
</head>
<body>
{body}
</body>
</html>
"""


def main() -> int:
    if not SRC.exists():
        print(f"error: {SRC} not found; run this from the repository root", file=sys.stderr)
        return 1

    source = SRC.read_text(encoding="utf-8")
    if SPLIT not in source:
        print(f"error: could not find {SPLIT!r} in {SRC}. The split between head "
              "material and page content has moved; update SPLIT.", file=sys.stderr)
        return 1

    head, body = source.split(SPLIT, 1)
    body = SPLIT + body

    for required in ("<title>", "<style>"):
        if required not in head:
            print(f"error: expected {required} before {SPLIT!r}", file=sys.stderr)
            return 1

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(SKELETON.format(head=head.strip(), body=body.strip()), encoding="utf-8")

    # Stop GitHub Pages running Jekyll over the output.
    (OUT.parent / ".nojekyll").write_text("", encoding="utf-8")

    print(f"wrote {OUT} ({OUT.stat().st_size:,} bytes) and {OUT.parent / '.nojekyll'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
