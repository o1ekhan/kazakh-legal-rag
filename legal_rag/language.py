"""Tell a Kazakh question from a Russian one."""

from __future__ import annotations

import re

KAZAKH_LETTERS = set("әғқңөұүһі")
# Kazakh words often typed on a Russian keyboard; none of them is a Russian word.
KAZAKH_WORDS = {
    "мен", "бойынша", "болады", "керек", "салык", "канша", "кандай", "калай", "туралы",
    "жумыс", "енбек", "ушин", "кашан", "кимге", "болама", "айыппул", "демалыс", "шарты",
}


def detect_language(text: str) -> str:
    lowered = text.lower()
    if KAZAKH_LETTERS & set(lowered):
        return "kk"
    return "kk" if KAZAKH_WORDS & set(re.findall(r"\w+", lowered)) else "ru"
