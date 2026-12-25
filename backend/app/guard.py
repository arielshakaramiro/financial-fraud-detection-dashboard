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
    missing = unsupported(" ".join([summary, *points]), evidence)
    if missing:
        found.append("these numbers are not in the evidence: " + ", ".join(missing[:5]))
    return found
