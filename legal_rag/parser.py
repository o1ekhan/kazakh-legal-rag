"""Turn the HTML of an Adilet act into chapter -> article -> paragraph."""

from __future__ import annotations

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup, Tag

NUMBER = r"\d+(?:-\d+)?"
# One heading element may hold several headings, with or without a line break
# between them ("Глава 4. Сделки Статья 147. Понятие сделки").
HEADING = re.compile(
    rf"(?P<article>\bСтатья\s+(?P<ru>{NUMBER})\.?|(?<![\d-])(?P<kk>{NUMBER})-бап\b\.?"
    # The Kazakh Civil Code omits "-бап" in the heading of a repealed article.
    r"|^(?P<bare>\d+-\d+)\.)"
    rf"|(?P<chapter>\bглава\s+{NUMBER}\.|(?<![\d-]){NUMBER}-тарау\.)"
    rf"|(?P<section>\b(?:под)?раздел\s+(?:{NUMBER}|[IVX]+)\.|(?<!\S)(?:{NUMBER}|[IVX]+)[- ]бөлім\.)"
    rf"|(?P<other>\bпараграф\s+{NUMBER}\.|(?<![\d-]){NUMBER}-параграф\.)",
    re.IGNORECASE,
)
ARTICLE_START = re.compile(rf"(?:Статья\s+{NUMBER}|{NUMBER}-бап)\b")
PARAGRAPH = re.compile(rf"({NUMBER})\.(?=\s*\D)")
# Seen once in the source: "4 Определение ..." right after paragraph 3.
PARAGRAPH_WITHOUT_DOT = re.compile(r"(\d+)\s+(?=[А-ЯЁӘІҢҒҮҰҚӨҺ])")
# Most repealed items are marked up as notes, but some are plain text.
REPEALED = re.compile(rf"(?:{NUMBER}[.)][\s–-]*)+[Ии]сключен[аоы]?\s+Законом\b")
EDITORIAL = re.compile(r"Примечание\s+(?:ИЗПИ|РЦПИ)!")
SIGNATURE = re.compile(
    r"(?:Президент\s+Республики\s+Казахстан|Қазақстан\s+Республикасының\s+Президенті)[\s|]*"
    r"(?:\w\.\s*\w+)?"
)


@dataclass(frozen=True)
class Paragraph:
    number: str | None
    text: str


@dataclass(frozen=True)
class Article:
    number: str
    title: str
    chapter: str
    anchor: str | None
    paragraphs: tuple[Paragraph, ...]


class _ArticleBuilder:
    def __init__(self, number: str, title: str, chapter: str, anchor: str | None) -> None:
        self.number, self.title, self.chapter, self.anchor = number, title, chapter, anchor
        self.parts: list[tuple[str | None, list[str]]] = []

    def add(self, text: str, numbered: bool = True) -> None:
        match = PARAGRAPH.match(text) if numbered else None
        previous = next((n for n, _ in reversed(self.parts) if n), None)
        if numbered and match is None and previous and previous.isdigit():
            match = PARAGRAPH_WITHOUT_DOT.match(text)
            if match and int(match[1]) != int(previous) + 1:
                match = None
        # Quoted or nested lists restart the numbering; they belong to the open paragraph.
        if match and (previous is None or _order(match[1]) > _order(previous)):
            self.parts.append((match[1], [text]))
        elif self.parts:
            self.parts[-1][1].append(text)
        else:
            self.parts.append((None, [text]))

    def build(self) -> Article:
        paragraphs = tuple(Paragraph(n, "\n".join(lines)) for n, lines in self.parts)
        return Article(self.number, self.title, self.chapter, self.anchor, paragraphs)


def _order(number: str) -> tuple[int, ...]:
    return tuple(int(part) for part in number.split("-"))


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _table_text(table: Tag) -> str:
    rows = (
        " | ".join(_clean(cell.get_text()) for cell in row.find_all(["td", "th"]))
        for row in table.find_all("tr")
    )
    return "\n".join(row for row in rows if row.strip(" |"))


def _is_note(tag: Tag) -> bool:
    if tag.name == "font":
        return str(tag.get("color", "")).lower() in {"#ff0000", "red"}
    return "note" in (tag.get("class") or [])


def _anchor(block: Tag) -> str | None:
    # In a combined heading the last anchor is the closest one to the article.
    names = [a["name"] for a in block.find_all("a", attrs={"name": True})]
    return names[-1] if names else block.get("id")


def parse_act(html: str) -> list[Article]:
    soup = BeautifulSoup(html, "lxml")
    root = soup.find("article")
    if root is None:
        raise ValueError("No <article> element: this is not the text of an act")
    for note in [tag for tag in root.find_all(["font", "span", "p"]) if _is_note(tag)]:
        note.extract()
    for line_break in root.find_all("br"):
        line_break.replace_with("\n")

    articles: list[_ArticleBuilder] = []
    chapter = ""
    # Loose text and links between blocks are the remains of editorial footnotes.
    for block in root.find_all(["p", "h3", "table"], recursive=False):
        if block.name == "table":
            text = _table_text(block)
            if SIGNATURE.fullmatch(text):
                break
            if text and articles:
                articles[-1].add(text, numbered=False)
            continue

        text = _clean(block.get_text())
        if not text or REPEALED.match(text) or EDITORIAL.match(text):
            continue
        if SIGNATURE.fullmatch(text):
            break
        if block.name == "p" and not (block.find("b") and ARTICLE_START.match(text)):
            if articles:
                articles[-1].add(text)
            continue

        matches = list(HEADING.finditer(text))
        for match, following in zip(matches, [*matches[1:], None]):
            segment = text[match.start() : following.start() if following else None].strip()
            if match["article"]:
                title = segment[len(match[0]) :].strip()
                number = match["ru"] or match["kk"] or match["bare"]
                articles.append(_ArticleBuilder(number, title, chapter, _anchor(block)))
            elif match["chapter"] or match["section"]:
                # A section without chapters stands in for the chapter.
                chapter = segment

    if not articles:
        raise ValueError("No articles found")
    return [article.build() for article in articles]
