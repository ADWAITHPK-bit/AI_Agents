import re


def commutativity_counterexamples(question):
    """Return operands from noncommuting pairs in a complete operation table."""
    wording = question.casefold()
    if not ("not commutative" in wording and "subset" in wording
            and "alphabetical" in wording and re.search(r"\bcomma[- ]separated\b", wording)):
        return None

    rows = []
    for line in question.splitlines():
        stripped_line = line.strip()
        if stripped_line.startswith("|"):
            cells = []
            for cell in stripped_line.strip("|").split("|"):
                cells.append(cell.strip())
            rows.append(cells)
    if len(rows) < 4 or not all(re.fullmatch(r":?-{3,}:?", cell) for cell in rows[1]):
        return None
    columns = rows[0][1:]
    elements = set(columns)
    if (not 2 <= len(columns) <= 25 or len(elements) != len(columns)
            or any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", item) for item in columns)
            or len(rows) != len(columns) + 2
            or any(len(row) != len(columns) + 1 for row in rows)):
        return None

    operation = {}
    for row in rows[2:]:
        operation[row[0]] = dict(zip(columns, row[1:]))
    if operation.keys() != elements:
        return None
    for row in operation.values():
        for value in row.values():
            if value not in elements:
                return None

    involved = set()
    for left in elements:
        for right in elements:
            if operation[left][right] != operation[right][left]:
                involved.add(left)
    return ", ".join(sorted(involved, key=str.casefold)) or None
