"""Checks on a model's answer before an analyst sees it."""
import re

LEVELS = ("approve", "verify", "block")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
MORE = "exceeds?|above|higher than|greater than|more than|melebihi|melampaui|di atas|lebih tinggi dari|lebih besar dari"
LESS = "below|under|less than|lower than|di bawah|kurang dari|lebih rendah dari|lebih kecil dari"
# "55% exceeds the 90% limit": two percentages with a comparing word between them
COMPARISON = re.compile(
    rf"(?=(\d+(?:[.,]\d+)?)\s*%([^%;]{{0,40}}?)\b({MORE}|{LESS})\b[^%;]{{0,40}}?(\d+(?:[.,]\d+)?)\s*%)", re.I)
NEGATION = re.compile(r"\b(not|never|tidak|belum)\b|n't", re.I)
PERCENT = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:%|percent\b|persen\b)", re.I)
TIMES = re.compile(r"(\d+[.,]\d+)\s*(?:x\b|×|times\b|kali\b)", re.I)


def readings(token: str) -> list[tuple[float, int]]:
    """Every (value, decimals) a number could mean, in English or Indonesian style."""
    found = []
    for thousands, decimal in ((",", "."), (".", ",")):
        plain = token.replace(thousands, "")
        if plain.count(decimal) <= 1:
            plain = plain.replace(decimal, ".")
            found.append((float(plain), len(plain.partition(".")[2])))
    return found


def unsupported(answer: str, evidence: str) -> list[str]:
    """Numbers in the answer that the evidence does not contain, allowing rounding."""
    known = {value for token in NUMBER.findall(evidence) for value, _ in readings(token)}
    known |= {value * 100 for value in known if value <= 1}
    bad = []
    for token in NUMBER.findall(answer):
        if not any(value <= 2 and places == 0 or
                   any(abs(value - k) <= 0.5 * 10 ** -places + 1e-9 for k in known)
                   for value, places in readings(token)):
            bad.append(token)
    return bad


def backwards(answer: str) -> list[str]:
    """Comparisons between two percentages that are the wrong way round."""
    bad = []
    for match in COMPARISON.finditer(answer):
        left, between, word, right = match.groups()
        a, b = (float(value.replace(",", ".")) for value in (left, right))
        holds = a > b if re.fullmatch(MORE, word, re.I) else a < b
        if holds == bool(NEGATION.search(between)):
            bad.append(f"{left}% {word} {right}%")
    return bad


def wrong_units(answer: str, evidence: str) -> list[str]:
    """A multiple of the usual amount written as a percentage, or the reverse."""
    ratios, percents = ([float(v) for v in re.findall(rf'"{key}":\s*(\d+(?:\.\d+)?)', evidence)]
                        for key in ("amount_vs_usual", r"\w*percent\w*"))

    def among(token: str, known: list[float]) -> bool:
        return any(abs(value - k) <= 0.5 * 10 ** -places + 1e-9
                   for value, places in readings(token) for k in known)

    return [match[0] for pattern, meant, other in ((PERCENT, ratios, percents), (TIMES, percents, ratios))
            for match in pattern.finditer(answer)
            if among(match[1], meant) and not among(match[1], other)]


def problems(answer: dict, evidence: str, policy: str, block_rule: bool) -> list[str]:
    """Why this answer cannot be shown. Empty means it passed."""
    choice, summary = answer.get("recommendation"), answer.get("summary")
    points = answer.get("evidence")
    if choice not in LEVELS or not isinstance(summary, str) or not summary.strip():
        return ["recommendation and summary are required"]
    if not isinstance(points, list) or not all(isinstance(p, str) for p in points):
        return ["evidence must be a list of short sentences"]
    found = []
    if len(summary.split()) > 110:
        found.append("summary is too long")
    step = LEVELS.index(choice) - LEVELS.index(policy)
    if step < 0:
        found.append(f"'{choice}' is less strict than the team's policy '{policy}', which you may not relax")
    if step > 1:
        found.append(f"'{choice}' is too far from the team's policy, which says '{policy}'")
    if block_rule and choice != "block":
        found.append("a blocking rule matched, so the recommendation must be 'block'")
    wrong = backwards(". ".join([summary, *points]))
    if wrong:
        found.append("these comparisons are the wrong way round: " + ", ".join(wrong[:3]))
    units = wrong_units(". ".join([summary, *points]), evidence)
    if units:
        found.append("these mix up 'times the usual amount' and percent: " + ", ".join(units[:3]))
    missing = unsupported(" ".join([summary, *points]), evidence)
    if missing:
        found.append("these numbers are not in the evidence: " + ", ".join(missing[:5]))
    return found
