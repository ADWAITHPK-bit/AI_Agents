import re


def expects_bare_count(question):
    """Identify count questions without an additional answer requirement."""
    return bool(re.match(r"\s*How many\b", question, re.IGNORECASE)) and not re.search(
        r"(?:\band|\?)\s+(?:which|what|who|why|how|when|where|list|explain|name)\b"
        r"|\band\s+(?:include|give|provide)\b"
        r"|\b(?:explain|justify|spell out|in words|show your work|include units)\b",
        question, re.IGNORECASE,
    )


def bare_count(answer):
    formatted = format_answer(answer)
    if re.fullmatch(r"[0-9]+", formatted):
        return formatted
    return None


def format_answer(answer):
    if answer is None:
        return ""

    answer = str(answer)

    # Remove leading and trailing whitespace
    answer = answer.strip()

    # Remove Markdown code fences surrounding the complete answer
    answer = re.sub(
        r"\A```(?:[a-zA-Z0-9_+-]+)?\n(.*?)\n?```\Z",
        r"\1",
        answer,
        flags=re.DOTALL
    )

    # Remove unnecessary answer prefixes
    answer = re.sub(
        r"^(?:final answer|answer)\s*:\s*",
        "",
        answer,
        flags=re.IGNORECASE
    )

    # Remove surrounding Markdown bold formatting
    if answer.startswith("**") and answer.endswith("**"):
        answer = answer[2:-2]

    # Remove any remaining surrounding whitespace
    return answer.strip()
