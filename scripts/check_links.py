"""Verify that all relative Markdown links and image references resolve on disk."""
from pathlib import Path
import re
import sys

LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def check_links(root: str = ".") -> list[str]:
    base = Path(root).resolve()
    md_files = (
        list(base.glob("*.md"))
        + list((base / "docs").glob("*.md"))
        + ([base / "firmware/README.md"] if (base / "firmware/README.md").exists() else [])
    )
    broken = []
    for md in sorted(md_files):
        text = md.read_text(encoding="utf-8", errors="ignore")
        # Skip fenced code blocks
        in_fence = False
        for i, line in enumerate(text.splitlines(), 1):
            if line.strip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            for m in LINK_RE.finditer(line):
                target = m.group(1).strip()
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                path_part = target.split("#", 1)[0]
                if not path_part:
                    continue
                resolved = (md.parent / path_part).resolve()
                if not resolved.exists():
                    broken.append(f"{md.relative_to(base)}:{i} -> {target}")
    return broken


if __name__ == "__main__":
    errs = check_links(".")
    if errs:
        for e in errs:
            print("BROKEN LINK:", e)
        sys.exit(1)
    print("markdown_links_ok")
