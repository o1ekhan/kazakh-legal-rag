"""Spell out abbreviations and colloquial names that the codes never use."""

from __future__ import annotations

import re

TERMS = {
    "ru": {
        r"НДС": "налог на добавленную стоимость",
        r"ИПН": "индивидуальный подоходный налог",
        r"КПН": "корпоративный подоходный налог",
        r"МРП": "месячный расчетный показатель",
        r"МЗП": "минимальный размер заработной платы",
        r"ЭСФ": "электронный счет-фактура",
        r"ИП": "индивидуальный предприниматель",
        r"упрощ[её]нк\w*": "специальный налоговый режим на основе упрощенной декларации",
    },
    "kk": {
        r"ҚҚС": "қосылған құн салығы",
        r"ЖТС": "жеке табыс салығы",
        r"КТС": "корпоративтік табыс салығы",
        r"АЕК": "айлық есептік көрсеткіш",
        r"ЕТЖ": "жалақының ең төмен мөлшері",
        r"ЭШФ": "электрондық шот-фактура",
        r"ЖК": "жеке кәсіпкер",
    },
}


def expand(question: str, language: str) -> str:
    """Append the full form of every known abbreviation to the question."""
    found = [
        full
        for pattern, full in TERMS[language].items()
        if re.search(rf"\b{pattern}\b", question, re.IGNORECASE)
    ]
    return f"{question} ({'; '.join(found)})" if found else question
