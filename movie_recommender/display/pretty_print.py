"""Pretty-printing and parsing utilities for recommendations and matrices.

Line format for a single recommendation (used by both format and parse):

    {rank}. {title} | {score:.6f}

Example:
    1. Toy Story (1995) | 0.843721
    2. Antz (1998) | 0.712004

The pipe delimiter and fixed-precision float allow unambiguous round-trip
parsing even when titles contain spaces or special characters.
"""

from __future__ import annotations

import re

from movie_recommender.data.models import Recommendation, UserItemMatrix

# Regex matching one formatted recommendation line
_REC_PATTERN = re.compile(
    r"^(?P<rank>\d+)\.\s+(?P<title>.+?)\s+\|\s+(?P<score>-?\d+\.\d+)$"
)


def format_recommendations(recs: list[Recommendation]) -> str:
    """Format a list of recommendations as a human-readable string.

    Each recommendation occupies one line in the format::

        {rank}. {title} | {score:.6f}

    Args:
        recs: List of Recommendation objects.

    Returns:
        A multiline string, one recommendation per line.
        Returns an empty string if *recs* is empty.
    """
    return "\n".join(
        f"{r.rank}. {r.title} | {r.score:.6f}" for r in recs
    )


def parse_recommendations(text: str) -> list[Recommendation]:
    """Parse a string produced by :func:`format_recommendations`.

    Args:
        text: A multiline string where each non-empty line follows the
              ``{rank}. {title} | {score}`` format.

    Returns:
        List of Recommendation objects reconstructed from *text*.
        Lines that do not match the expected format are silently skipped.
    """
    results: list[Recommendation] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        m = _REC_PATTERN.match(line)
        if m:
            results.append(
                Recommendation(
                    rank=int(m.group("rank")),
                    title=m.group("title"),
                    score=float(m.group("score")),
                )
            )
    return results


def format_user_item_matrix(matrix: UserItemMatrix, max_movies: int = 10) -> str:
    """Render a UserItemMatrix as a human-readable table.

    Rows represent users and columns represent movies. Only the first
    *max_movies* movies are shown to keep output manageable for large matrices.

    Args:
        matrix: A UserItemMatrix instance.
        max_movies: Maximum number of movie columns to display.

    Returns:
        A formatted string table with users as rows and movies as columns.
    """
    displayed_movie_ids = matrix.movie_ids[:max_movies]
    truncated = len(matrix.movie_ids) > max_movies

    # Build header row: short movie titles (truncated to 12 chars)
    col_width = 8
    header_labels = [
        matrix.movie_id_to_title.get(mid, str(mid))[:col_width]
        for mid in displayed_movie_ids
    ]
    user_col_width = 8
    header = f"{'UserID':<{user_col_width}}" + "".join(
        f"{lbl:>{col_width}}" for lbl in header_labels
    )
    if truncated:
        header += f"  ... (+{len(matrix.movie_ids) - max_movies} more)"

    separator = "-" * len(header)

    # Build data rows
    dense = matrix.matrix.toarray()
    rows: list[str] = [header, separator]
    for i, uid in enumerate(matrix.user_ids):
        row_vals = dense[i, : len(displayed_movie_ids)]
        row_str = f"{uid:<{user_col_width}}" + "".join(
            f"{v:>{col_width}.1f}" for v in row_vals
        )
        rows.append(row_str)

    return "\n".join(rows)
