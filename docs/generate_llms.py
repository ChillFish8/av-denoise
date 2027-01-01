#!/usr/bin/env python3
"""Generate llms.txt, llms-full.txt, and clean raw Markdown copies for LLMs."""

from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

FRONTMATTER_RE = re.compile(r"\A\+\+\+\s*\n(.*?)\n\+\+\+\s*\n?", re.DOTALL)
TITLE_RE = re.compile(r'^title\s*=\s*"([^"]+)"', re.MULTILINE)
WEIGHT_RE = re.compile(r"^weight\s*=\s*(\d+)", re.MULTILINE)
BASE_URL_RE = re.compile(r'^base_url\s*=\s*"([^"]+)"', re.MULTILINE)
SITE_TITLE_RE = re.compile(r'^title\s*=\s*"([^"]+)"', re.MULTILINE)
SITE_DESC_RE = re.compile(r'^description\s*=\s*"([^"]+)"', re.MULTILINE)

TAB_MARKER_RE = re.compile(r"<!--\s*tab:\s*([^|>]+?)(?:\s*\|\s*icon:[^>-]+)?\s*-->")
TABS_OPEN_RE = re.compile(r"\{%\s*<tabs[^>]*>\s*%\}")
TABS_CLOSE_RE = re.compile(r"\{%\s*</tabs>\s*%\}")
COLLAPSE_OPEN_RE = re.compile(r"\{%\s*<collapse\b([^>]*)>\s*%\}")
COLLAPSE_CLOSE_RE = re.compile(r"\{%\s*</collapse>\s*%\}")
CALLOUT_OPEN_RE = re.compile(r"\{%\s*<callout\b([^>]*)>\s*%\}")
CALLOUT_CLOSE_RE = re.compile(r"\{%\s*</callout>\s*%\}")
ATTR_RE = re.compile(r'(\w+)\s*=\s*"([^"]*)"')

DEFAULT_WEIGHT = 9999


@dataclass(frozen=True)
class SiteConfig:
    title: str
    description: str
    base_url: str


@dataclass(frozen=True)
class DocPage:
    weight: int
    title: str
    relative_path: Path
    markdown: str


@dataclass(frozen=True)
class DocSection:
    weight: int
    title: str
    pages: list[DocPage]


def parse_frontmatter(raw: str) -> tuple[str, int, str]:
    """Parses title, weight, and body from Zola TOML frontmatter.

    Args:
        raw: Full Markdown file contents.

    Returns:
        Tuple of `(title, weight, body)`.
    """
    match = FRONTMATTER_RE.match(raw)
    if not match:
        return "", DEFAULT_WEIGHT, raw

    header = match.group(1)
    body = raw[match.end() :]
    title_match = TITLE_RE.search(header)
    weight_match = WEIGHT_RE.search(header)
    title = title_match.group(1) if title_match else ""
    weight = int(weight_match.group(1)) if weight_match else DEFAULT_WEIGHT

    return title, weight, body


def replace_tab_marker(match: re.Match[str]) -> str:
    label = match.group(1).strip()
    return f"\n#### {label}\n"


def replace_collapse(match: re.Match[str]) -> str:
    attrs = dict(ATTR_RE.findall(match.group(1)))
    title = attrs.get("title", "").strip()
    return f"\n#### {title}\n" if title else ""


def replace_callout(match: re.Match[str]) -> str:
    attrs = dict(ATTR_RE.findall(match.group(1)))
    kind = attrs.get("type", "note").strip().upper()
    title = attrs.get("title", "").strip()
    header = f"{kind}: {title}" if title else kind
    return f"\n> **{header}**\n"


def clean_shortcodes(body: str) -> str:
    """Converts Zola shortcode blocks into plain, LLM-friendly Markdown.

    Args:
        body: Page Markdown after frontmatter removal.

    Returns:
        Cleaned Markdown ending with a single trailing newline.
    """
    text = TABS_OPEN_RE.sub("", body)
    text = TABS_CLOSE_RE.sub("", text)
    text = TAB_MARKER_RE.sub(replace_tab_marker, text)
    text = COLLAPSE_OPEN_RE.sub(replace_collapse, text)
    text = COLLAPSE_CLOSE_RE.sub("", text)
    text = CALLOUT_OPEN_RE.sub(replace_callout, text)
    text = CALLOUT_CLOSE_RE.sub("", text)
    text = text.replace("<br/>", "  \n").replace("<br>", "  \n")
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip() + "\n"


def read_site_config(docs_dir: Path) -> SiteConfig:
    """Reads site title, description, and base URL from `zola.toml`.

    Args:
        docs_dir: Path to the Zola docs directory.

    Returns:
        Parsed `SiteConfig` values.
    """
    config_text = (docs_dir / "zola.toml").read_text(encoding="utf-8")
    title_match = SITE_TITLE_RE.search(config_text)
    description_match = SITE_DESC_RE.search(config_text)
    base_url_match = BASE_URL_RE.search(config_text)

    title = title_match.group(1) if title_match else "Documentation"
    description = description_match.group(1) if description_match else ""
    base_url = base_url_match.group(1).rstrip("/") if base_url_match else ""

    return SiteConfig(title=title, description=description, base_url=base_url)


def page_sort_key(page: DocPage) -> tuple[int, str]:
    return page.weight, page.title.lower()


def section_sort_key(section: DocSection) -> tuple[int, str]:
    return section.weight, section.title.lower()


def load_page(markdown_file: Path, content_dir: Path) -> DocPage | None:
    """Loads and cleans a single Markdown page, skipping empty pages.

    Args:
        markdown_file: Path to the Markdown file.
        content_dir: Root Zola `content/` directory.

    Returns:
        A `DocPage`, or `None` if the page has no body content.
    """
    raw = markdown_file.read_text(encoding="utf-8")
    title, weight, body = parse_frontmatter(raw)
    cleaned = clean_shortcodes(body)
    if not cleaned.strip():
        return None

    relative_path = markdown_file.relative_to(content_dir)
    rendered = f"# {title}\n\n{cleaned}" if title else cleaned

    return DocPage(
        weight=weight,
        title=title or markdown_file.stem,
        relative_path=relative_path,
        markdown=rendered,
    )


def load_section(section_dir: Path, content_dir: Path) -> DocSection | None:
    """Loads a documentation section directory and its sorted child pages.

    Args:
        section_dir: Subdirectory under `content/`.
        content_dir: Root Zola `content/` directory.

    Returns:
        A `DocSection` when at least one non-empty page exists, otherwise `None`.
    """
    section_title = section_dir.name.replace("-", " ").title()
    section_weight = DEFAULT_WEIGHT

    index_file = section_dir / "_index.md"
    if index_file.is_file():
        index_raw = index_file.read_text(encoding="utf-8")
        parsed_title, parsed_weight, _ = parse_frontmatter(index_raw)
        if parsed_title:
            section_title = parsed_title
        section_weight = parsed_weight

    pages: list[DocPage] = []
    for markdown_file in sorted(section_dir.glob("*.md")):
        if markdown_file.name == "_index.md":
            continue

        page = load_page(markdown_file, content_dir)
        if page is not None:
            pages.append(page)

    if not pages:
        return None

    pages.sort(key=page_sort_key)

    return DocSection(weight=section_weight, title=section_title, pages=pages)


def collect_content(content_dir: Path) -> tuple[list[DocPage], list[DocSection]]:
    """Collects sorted root pages and documentation sections from `content_dir`.

    Args:
        content_dir: Root Zola `content/` directory.

    Returns:
        Tuple of `(root_pages, sections)` ordered by weight then title.
    """
    root_pages: list[DocPage] = []
    sections: list[DocSection] = []

    for entry in sorted(content_dir.iterdir()):
        if entry.is_dir():
            section = load_section(entry, content_dir)
            if section is not None:
                sections.append(section)
            continue

        if entry.suffix == ".md" and entry.name != "_index.md":
            page = load_page(entry, content_dir)
            if page is not None:
                root_pages.append(page)

    root_pages.sort(key=page_sort_key)
    sections.sort(key=section_sort_key)

    return root_pages, sections


def write_page(page: DocPage, public_dir: Path, llms_dir: Path, base_url: str) -> str:
    """Writes a cleaned Markdown page under both `/llms/` and its matching site path.

    Args:
        page: Rendered documentation page.
        public_dir: Zola output `public/` directory.
        llms_dir: Output `public/llms/` directory.
        base_url: Public base URL (empty for relative links).

    Returns:
        URL pointing to the page under `/llms/`.
    """
    for output_root in (llms_dir, public_dir):
        destination = output_root / page.relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(page.markdown, encoding="utf-8")

    relative_posix = page.relative_path.as_posix()
    return f"{base_url}/llms/{relative_posix}" if base_url else f"/llms/{relative_posix}"


def append_section(
    heading: str,
    pages: list[DocPage],
    public_dir: Path,
    llms_dir: Path,
    base_url: str,
    index_lines: list[str],
    full_parts: list[str],
) -> None:
    index_lines.append(f"## {heading}")
    index_lines.append("")

    for page in pages:
        url = write_page(page, public_dir, llms_dir, base_url)
        index_lines.append(f"- [{page.title}]({url})")
        full_parts.append(page.markdown)
        full_parts.append("---\n")

    index_lines.append("")


def main() -> int:
    docs_dir = Path(__file__).resolve().parent
    content_dir = docs_dir / "content"
    public_dir = docs_dir / "public"
    llms_dir = public_dir / "llms"

    site = read_site_config(docs_dir)
    env_base_url = os.environ.get("LLMS_BASE_URL", "").strip().rstrip("/")
    base_url = env_base_url or site.base_url

    public_dir.mkdir(parents=True, exist_ok=True)
    llms_dir.mkdir(parents=True, exist_ok=True)

    root_pages, sections = collect_content(content_dir)

    index_lines: list[str] = [f"# {site.title}", ""]
    full_parts: list[str] = [f"# {site.title}", ""]

    if site.description:
        index_lines.append(f"> {site.description}")
        index_lines.append("")
        full_parts.append(f"> {site.description}")
        full_parts.append("")

    full_url = f"{base_url}/llms-full.txt" if base_url else "/llms-full.txt"
    index_lines.append(f"Full documentation in a single Markdown file: {full_url}")
    index_lines.append("")

    if root_pages:
        append_section("Overview", root_pages, public_dir, llms_dir, base_url, index_lines, full_parts)

    for section in sections:
        append_section(section.title, section.pages, public_dir, llms_dir, base_url, index_lines, full_parts)

    index_content = "\n".join(index_lines).strip() + "\n"
    full_content = "\n".join(full_parts).strip() + "\n"

    (public_dir / "llms.txt").write_text(index_content, encoding="utf-8")
    (public_dir / "llms-full.txt").write_text(full_content, encoding="utf-8")

    return 0


if __name__ == "__main__":
    sys.exit(main())
