"""
Name Matching Service
=====================
Trigram-based (``pg_trgm``) name resolution shared by the faculty and staff
directory lookups.

This is the **last** step of the directory search chain, never the first one.
The two families of callers reach it by different routes:

``search_faculty_db`` / ``search_staff_db``
    1. full-text   — ``websearch_to_tsquery`` via PostgresFullTextRetriever
    2. similarity  — this module, only when full-text returned nothing

``get_faculty_details_db`` / ``get_staff_details_db`` (and the matching MCP tools,
which have no token-overlap step)
    1. exact          — ``name ILIKE '%query%' OR email ILIKE '%query%'``
    2. token-overlap  — ``name ILIKE`` per query token, best token count wins
    3. similarity     — this module, only when 1 and 2 returned nothing

It resolves a *misspelled query to a real directory name*; the caller then
renders that name through its own existing exact-lookup formatting, so no
response format is duplicated here. Because the answer may be wrong, callers
must prefix ``fuzzy_match_notice()`` so the reply names both what the user
typed and who was actually matched.

Threshold evidence
------------------
Measured with PostgreSQL 16 / pg_trgm 1.6 over the live DA-IICT directory
(122 faculty + 91 staff names), ordered by word_similarity:

    query               top match              word_sim  similarity
    Vijayvargia         Ankit vijayvargiya      0.833     0.476     (want)
    Sunita              Sunitha v               0.714     0.417     (want)
    Chandar             Ankush chander          0.625     0.278     (want)
    Vijay Vargia        Ankit vijayvargiya      0.571     0.348     (want)
    -------------------------------------------------------- 0.55 cut
    Rajesh Khanna       Rajesh Patel            0.500     0.350     (reject)
    Vijay Vargia        Prince vijay            0.500     0.316     (reject)
    Priyanka Deshmukh   Priyank Santola         0.389     0.259     (reject)
    Elon Musk           Rahul muthu             0.200     0.100     (reject)

Neither PostgreSQL default works here: ``similarity_threshold`` (0.3) admits
"Priyank Santola" for "Priyanka Deshmukh", and ``word_similarity_threshold``
(0.6) rejects "Vijay Vargia" at 0.571. Plain ``similarity()`` cannot separate
the two groups at any threshold — "Chandar" scores 0.278 against its correct
match while unrelated "Rajesh Khanna" scores 0.350. Hence word_similarity at
0.55: above every unrelated score observed, at or below every required match.
"""
from difflib import SequenceMatcher
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core import config
from core.database import db_connection

logger = config.get_logger("api.services.name_matching")

# Minimum word_similarity for a candidate to be considered the same person.
# Deliberately tuned — see the module docstring for the measurements.
TRGM_WORD_SIMILARITY_THRESHOLD = 0.55

# Relaxed threshold used only to surface "Did you mean...?" candidate suggestions
# when the primary exact, token, and 0.55 similarity paths all return nothing.
# Tuned to 0.42 so 2-letter prefix coincidences like "naitik" vs "nair" (0.33)
# are rejected while swapped/misspelled names like "thakur" vs "Thakor" pass.
TRGM_SUGGESTION_THRESHOLD = 0.42

# word_similarity() measures how much of the query is contained in the name, so
# very short queries match almost everything ("an" scores 1.0 against "Anand").
# Anything this short is already handled by the exact ILIKE substring path.
MIN_QUERY_LENGTH = 4

# A misspelling should resolve to one person; a handful of alternatives is a
# safety net for the caller, not a search result page.
DEFAULT_CANDIDATE_LIMIT = 3
DEFAULT_SUGGESTION_LIMIT = 5

# Table -> searchable name column mapping; interpolated into SQL, so whitelisted.
_TABLE_NAME_COLUMNS = {
    "faculty": "name",
    "staff": "name",
    "doctoral_scholars": "name",
    "timetables": "faculty_name",
}
_ALLOWED_TABLES = tuple(_TABLE_NAME_COLUMNS.keys())

# is_local is passed as a parameter and is always true: the threshold must never
# survive this call on a connection that goes back into the pool.
_THRESHOLD_SQL = "SELECT set_config('pg_trgm.word_similarity_threshold', %s, %s);"


def _similarity_sql(table: str) -> str:
    """Build the ranked similarity query for `table` (whitelisted)."""
    if table not in _TABLE_NAME_COLUMNS:
        raise ValueError(
            f"Unsupported table for similarity search: {table!r}. "
            f"Expected one of {_ALLOWED_TABLES}."
        )
    col = _TABLE_NAME_COLUMNS[table]
    group_by_sql = f"\n        GROUP BY {col}" if table == "timetables" else ""
    # `%s <%% name` (the word_similarity operator) rather than a bare function
    # call in WHERE, so the GIN trigram index on name is usable. Ties are
    # common on a single shared token ("Chandar" ties three names at 0.625),
    # so ordering falls through to full-string similarity and then name for a
    # deterministic winner.
    return f"""
        SELECT {col}
        FROM {table}
        WHERE %s <%% {col}{group_by_sql}
        ORDER BY word_similarity(%s, {col}) DESC,
                 similarity(%s, {col}) DESC,
                 {col} ASC
        LIMIT %s;
    """


def find_similar_names(
    table: str,
    query: str,
    limit: int = DEFAULT_CANDIDATE_LIMIT,
    cursor=None,
    threshold: Optional[float] = None,
) -> List[str]:
    """
    Return directory names similar to `query`, best match first.

    Args:
        table: One of 'faculty', 'staff', 'doctoral_scholars', or 'timetables'.
        query: The (possibly misspelled) name the user typed.
        limit: Maximum candidates to return.
        cursor: An open cursor to reuse. Callers already holding one must pass
            it, so this never checks a second connection out of the pool while
            the caller's is still in use.
        threshold: Minimum pg_trgm word_similarity score.

    Returns an empty list when nothing clears the similarity threshold, when
    the query is too short to match safely, or when the lookup fails.
    """
    if threshold is None:
        threshold = TRGM_WORD_SIMILARITY_THRESHOLD
    sql = _similarity_sql(table)  # validate the table before touching the DB
    cleaned = (query or "").strip()
    if len(cleaned) < MIN_QUERY_LENGTH:
        return []

    def _run(cur) -> List[str]:
        # The `<%` operator reads its cut-off from a GUC, so the setting must
        # still be in effect when the SELECT runs — but it must not outlive this
        # call, because pooled connections are handed to other callers
        # afterwards. The setting is therefore always transaction-local: the
        # pool's connections have autocommit off, so both statements share the
        # transaction the pool commits on exit. An autocommit connection has no
        # such transaction, so one is opened here and rolled back below; this
        # function only reads.
        started_transaction = False
        if getattr(cur.connection, "autocommit", False):
            cur.execute("BEGIN;")
            started_transaction = True
        try:
            cur.execute(_THRESHOLD_SQL, (str(threshold), True))
            cur.execute(sql, (cleaned, cleaned, cleaned, limit))
            return [row[0] for row in cur.fetchall()]
        finally:
            if started_transaction:
                # Discards the local threshold and clears the aborted state a
                # failed statement would otherwise leave behind.
                try:
                    cur.execute("ROLLBACK;")
                except Exception as rollback_error:
                    logger.error(
                        f"Failed to roll back similarity transaction: {rollback_error}"
                    )

    try:
        if cursor is not None:
            # Reuse the caller's cursor: avoids a second pool checkout while the
            # caller still holds one, and keeps the threshold local to the
            # caller's transaction.
            names = _run(cursor)
        else:
            with db_connection() as conn:
                with conn.cursor() as own_cursor:
                    names = _run(own_cursor)

        if names:
            logger.info(
                f"Similarity fallback matched {table} name(s) {names} for query '{cleaned}'."
            )
        return names
    except Exception as e:
        logger.error(f"find_similar_names failed for {table} query '{cleaned}': {e}")
        return []


def suggest_similar_names(
    table: str,
    query: str,
    limit: int = DEFAULT_SUGGESTION_LIMIT,
    cursor=None,
) -> List[str]:
    """
    Return top candidate names at a relaxed similarity threshold for
    "Did you mean...?" suggestions when exact and strict fuzzy matching miss.

    Matches both the full query and individual tokens (>= 3 chars) so swapped
    word order (e.g. 'naitik thakur' vs 'Thakor Naitik') still ranks at the top.
    """
    if table not in _TABLE_NAME_COLUMNS:
        raise ValueError(
            f"Unsupported table for similarity search: {table!r}. "
            f"Expected one of {_ALLOWED_TABLES}."
        )
    cleaned = (query or "").strip()
    if len(cleaned) < MIN_QUERY_LENGTH:
        return []

    col = _TABLE_NAME_COLUMNS[table]
    group_by_sql = f"\n        GROUP BY {col}" if table == "timetables" else ""
    tokens = [t for t in re.findall(r"[a-z0-9]+", cleaned.lower()) if len(t) >= 3][:4]

    # Single-token queries reuse the standard similarity path directly.
    if len(tokens) <= 1:
        return find_similar_names(
            table,
            cleaned,
            limit=limit,
            cursor=cursor,
            threshold=TRGM_SUGGESTION_THRESHOLD,
        )

    where_clauses = ["%s <%% " + col] + [f"%s <%% {col}" for _ in tokens]
    where_sql = " OR ".join(where_clauses)
    score_terms = [f"word_similarity(%s, {col})"] + [
        f"word_similarity(%s, {col})" for _ in tokens
    ]
    score_sql = " + ".join(score_terms)

    sql = f"""
        SELECT {col}
        FROM {table}
        WHERE {where_sql}{group_by_sql}
        ORDER BY ({score_sql}) DESC,
                 similarity(%s, {col}) DESC,
                 {col} ASC
        LIMIT %s;
    """
    params = (
        [cleaned] + tokens
        + [cleaned] + tokens
        + [cleaned, limit]
    )

    def _run(cur) -> List[str]:
        started_transaction = False
        if getattr(cur.connection, "autocommit", False):
            cur.execute("BEGIN;")
            started_transaction = True
        try:
            cur.execute(_THRESHOLD_SQL, (str(TRGM_SUGGESTION_THRESHOLD), True))
            cur.execute(sql, tuple(params))
            return [row[0] for row in cur.fetchall()]
        finally:
            if started_transaction:
                try:
                    cur.execute("ROLLBACK;")
                except Exception as rollback_error:
                    logger.error(
                        f"Failed to roll back similarity transaction: {rollback_error}"
                    )

    try:
        if cursor is not None:
            names = _run(cursor)
        else:
            with db_connection() as conn:
                with conn.cursor() as own_cursor:
                    names = _run(own_cursor)
        if names:
            logger.info(
                f"Suggestion fallback matched {table} name(s) {names} for query '{cleaned}'."
            )
        return names
    except Exception as e:
        logger.error(f"suggest_similar_names failed for {table} query '{cleaned}': {e}")
        return []


def did_you_mean_message(
    query: str,
    suggestions: List[str],
    entity_label: str = "records",
) -> str:
    """Format a user-facing 'Did you mean...?' response from candidate names."""
    bullets = "\n".join(f"- **{name}**" for name in suggestions)
    return (
        f"I couldn't find any {entity_label} matching **'{query}'**.\n\n"
        f"Did you mean one of these?\n{bullets}"
    )


def rank_suggestions(query: str, candidates: List[str], limit: int = DEFAULT_SUGGESTION_LIMIT) -> List[str]:
    """Re-rank and deduplicate candidate names by token + full-string similarity."""
    q_lower = query.strip().lower()
    q_nospace = re.sub(r"\s+", "", q_lower)
    tokens = [t for t in re.findall(r"[a-z0-9]+", q_lower) if len(t) >= 3]

    seen = set()
    unique: List[str] = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            unique.append(c)

    def _score(name: str) -> Tuple[int, float, float]:
        n_lower = name.strip().lower()
        n_words = set(re.findall(r"[a-z0-9]+", n_lower))
        n_nospace = re.sub(r"\s+", "", n_lower)
        word_hits = sum(1 for t in tokens if t in n_words)
        token_best = sum(
            max((SequenceMatcher(None, t, w).ratio() for w in n_words), default=0.0)
            for t in tokens
        )
        full_sim = max(
            SequenceMatcher(None, q_lower, n_lower).ratio(),
            SequenceMatcher(None, q_nospace, n_nospace).ratio(),
        )
        return (word_hits, token_best, full_sim)

    unique.sort(key=_score, reverse=True)
    return unique[:limit]


_DIRECTORY_LABELS = (
    ("faculty", "Faculty"),
    ("staff", "Staff"),
    ("doctoral_scholars", "PhD Scholar"),
)


def suggest_across_directories(
    query: str,
    limit: int = DEFAULT_SUGGESTION_LIMIT,
    cursor=None,
) -> List[str]:
    """Search faculty, staff, and doctoral_scholars for top 'Did you mean' matches."""
    tagged: Dict[str, str] = {}
    all_names: List[str] = []
    for table, label in _DIRECTORY_LABELS:
        hits = suggest_similar_names(table, query, limit=limit, cursor=cursor)
        for name in hits:
            if name not in tagged:
                tagged[name] = label
                all_names.append(name)

    ranked = rank_suggestions(query, all_names, limit=limit)
    return [f"{name} ({tagged[name]})" for name in ranked]


def pick_best_token_candidate(
    query: str,
    candidates: Sequence[Tuple[Any, ...]],
) -> Optional[Tuple[Any, ...]]:
    """Select the strongest candidate from a SQL token-ILIKE result set.

    Prevents false positives like 'jay prakakssh' matching 'Ajay beniwal' solely
    because 'jay' is a substring of 'ajay'. A candidate is accepted only if it
    matches at least one whole word token OR achieves >= 0.65 full-string
    similarity (with or without spaces).
    """
    if not candidates:
        return None
    q_lower = query.strip().lower()
    q_nospace = re.sub(r"\s+", "", q_lower)
    tokens = [t for t in q_lower.split() if len(t) >= 3]

    def _score(row: Tuple[Any, ...]) -> Tuple[int, int, float]:
        name_lower = str(row[0]).strip().lower()
        name_words = set(re.findall(r"[a-z0-9]+", name_lower))
        name_nospace = re.sub(r"\s+", "", name_lower)
        word_hits = sum(1 for t in tokens if t in name_words)
        sub_hits = sum(1 for t in tokens if t in name_lower)
        sim = max(
            SequenceMatcher(None, q_lower, name_lower).ratio(),
            SequenceMatcher(None, q_nospace, name_nospace).ratio(),
        )
        return (word_hits, sub_hits, sim)

    best = max(candidates, key=_score)
    word_hits, _, sim = _score(best)
    if word_hits >= 1 or sim >= 0.65:
        return best
    return None


def fuzzy_match_notice(query: str, matched_name: str) -> str:
    """
    Disclosure banner for a result whose name differs from what was typed —
    used by both the token-overlap and the similarity fallbacks.

    The match may be wrong, so the reply must never read as if the user's
    spelling was found: it states what was typed and who was actually matched.
    """
    return (
        f"> No exact match for **'{query}'** in the directory. "
        f"Showing the closest name found: **{matched_name}**.\n"
        f"> If that is not who you meant, please check the spelling.\n"
    )
