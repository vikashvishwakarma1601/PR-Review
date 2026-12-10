from src.schema import ReviewComment

MAX_INLINE_COMMENTS = 10

_SEVERITY_RANK = {"critical": 0, "major": 1, "minor": 2, "nit": 3}


def cap_inline_comments(comments: list[ReviewComment]) -> list[ReviewComment]:
    """Return at most MAX_INLINE_COMMENTS, preferring higher severity.

    Kept comments are ordered critical first.
    """
    if len(comments) <= MAX_INLINE_COMMENTS:
        return comments
    ranked = sorted(comments, key=lambda comment: _SEVERITY_RANK[comment.severity])
    return ranked[-MAX_INLINE_COMMENTS:]
