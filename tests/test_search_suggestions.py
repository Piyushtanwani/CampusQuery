"""
Unit tests for typo-tolerant "Did you mean...?" suggestions and boundary cases
across faculty, staff, scholars, library books, and timetable faculty lookups.
"""
from unittest.mock import MagicMock, patch

import pytest


def _run_async(coro):
    """Drive a non-blocking async coroutine without creating a ProactorEventLoop socketpair."""
    try:
        coro.send(None)
    except StopIteration as exc:
        return exc.value
    raise RuntimeError("Unexpected await in unit test coroutine")

from api.services.name_matching import (
    MIN_QUERY_LENGTH,
    TRGM_SUGGESTION_THRESHOLD,
    _similarity_sql,
    did_you_mean_message,
    pick_best_token_candidate,
    rank_suggestions,
    suggest_similar_names,
)


def _mock_db(cursor):
    conn = MagicMock()
    conn.autocommit = False
    conn.__enter__ = MagicMock(return_value=conn)
    conn.__exit__ = MagicMock(return_value=False)
    conn.cursor.return_value.__enter__ = MagicMock(return_value=cursor)
    conn.cursor.return_value.__exit__ = MagicMock(return_value=False)
    cursor.connection = conn
    return conn


class TestNameMatchingSuggestions:
    def test_supports_scholars_and_timetables_tables(self):
        scholars_sql = " ".join(_similarity_sql("doctoral_scholars").split())
        assert "FROM doctoral_scholars" in scholars_sql
        assert "WHERE %s <%% name" in scholars_sql

        tt_sql = " ".join(_similarity_sql("timetables").split())
        assert "SELECT faculty_name FROM timetables" in tt_sql
        assert "GROUP BY faculty_name" in tt_sql
        assert "WHERE %s <%% faculty_name" in tt_sql

    def test_suggest_similar_names_rejects_unwhitelisted_table(self):
        with patch("api.services.name_matching.db_connection") as mock_db:
            with pytest.raises(ValueError):
                suggest_similar_names("users", "admin")
        mock_db.assert_not_called()

    def test_suggest_similar_names_boundary_length_short_circuits(self):
        with patch("api.services.name_matching.db_connection") as mock_db:
            assert suggest_similar_names("faculty", "") == []
            assert suggest_similar_names("faculty", "   ") == []
            assert suggest_similar_names("faculty", "a" * (MIN_QUERY_LENGTH - 1)) == []
        mock_db.assert_not_called()

    def test_suggest_similar_names_at_exact_min_length_queries_db(self):
        cursor = MagicMock()
        cursor.fetchall.return_value = [("Jayprakash Sahu",)]
        with patch("api.services.name_matching.db_connection", return_value=_mock_db(cursor)):
            names = suggest_similar_names("faculty", "jayp", limit=5)

        assert names == ["Jayprakash Sahu"]
        set_call = cursor.execute.call_args_list[0]
        assert set_call.args[1] == (str(TRGM_SUGGESTION_THRESHOLD), True)

    def test_suggest_similar_names_multi_token_swapped_order(self):
        """Swapped token queries like 'naitik thakur' must query each token too."""
        cursor = MagicMock()
        cursor.fetchall.return_value = [("Thakor Naitik",)]
        with patch("api.services.name_matching.db_connection", return_value=_mock_db(cursor)):
            names = suggest_similar_names("faculty", "naitik thakur", limit=5)

        assert names == ["Thakor Naitik"]
        select_sql, params = cursor.execute.call_args_list[1].args
        assert "word_similarity(%s, name)" in select_sql
        assert "naitik" in params
        assert "thakur" in params

    def test_did_you_mean_message_format(self):
        msg = did_you_mean_message("jayprkash", ["Jayprakash Sahu", "Prakash Patel"], "faculty member")
        assert "jayprkash" in msg
        assert "Did you mean" in msg
        assert "**Jayprakash Sahu**" in msg
        assert "**Prakash Patel**" in msg

    def test_rank_suggestions_prefers_thakor_naitik_over_weak_faculty_hits(self):
        ranked = rank_suggestions(
            "naitik thakur",
            ["Atul v. nair", "Aditi nath sarkar", "Thakor Naitik"],
            limit=5,
        )
        assert ranked[0] == "Thakor Naitik"

    def test_faculty_search_combines_staff_and_scholar_suggestions_and_ranks_thakor_naitik_first(self):
        with patch("api.services.faculty_service.PostgresFullTextRetriever") as mock_ret, \
             patch("api.services.faculty_service.find_similar_names", return_value=[]), \
             patch("api.services.name_matching.suggest_similar_names",
                   side_effect=[["Atul v. nair"], [], ["Thakor Naitik"]]):
            mock_ret.return_value.retrieve_faculty.return_value = []
            from api.services.faculty_service import search_faculty_db
            res = search_faculty_db("naitik thakur")

        assert "Did you mean" in res
        assert "Thakor Naitik (PhD Scholar)" in res
        assert res.index("Thakor Naitik") < res.index("Atul v. nair")


class TestTokenOverlapRegression:
    def test_jay_prakakssh_does_not_falsely_pick_ajay_beniwal(self):
        """Regression: 'jay' inside 'Ajay' must not hijack 'jay prakakssh'."""
        ajay_row = ("Ajay beniwal", "ajay_beniwal@dau.ac.in", "", "", "", "", "", "", "Regular")
        assert pick_best_token_candidate("jay prakakssh", [ajay_row]) is None

    def test_jay_prakakssh_prefers_jayprakash_over_ajay_beniwal(self):
        ajay_row = ("Ajay beniwal", "ajay_beniwal@dau.ac.in", "", "", "", "", "", "", "Regular")
        jay_row = ("Jayprakash", "jayprakash@dau.ac.in", "", "", "", "", "", "", "Regular")
        chosen = pick_best_token_candidate("jay prakakssh", [ajay_row, jay_row])
        assert chosen is not None
        assert chosen[0] == "Jayprakash"

    def test_faculty_details_jay_prakakssh_falls_back_to_did_you_mean(self):
        cursor = MagicMock()
        cursor.fetchone.return_value = None
        cursor.fetchall.return_value = [
            ("Ajay beniwal", "ajay_beniwal@dau.ac.in", "", "", "", "", "", "", "Regular")
        ]
        with patch("api.services.faculty_service.db_connection", return_value=_mock_db(cursor)), \
             patch("api.services.faculty_service.find_similar_names", return_value=[]), \
             patch("api.services.faculty_service.suggest_across_directories",
                   return_value=["Jayprakash (Faculty)", "Prakash Patel (Faculty)"]):
            from api.services.faculty_service import get_faculty_details_db
            res = get_faculty_details_db("jay prakakssh")

        assert "Ajay beniwal" not in res
        assert "Did you mean" in res
        assert "**Jayprakash (Faculty)**" in res


class TestFacultyAndStaffDidYouMean:
    def test_faculty_search_returns_did_you_mean_when_no_strict_match(self):
        with patch("api.services.faculty_service.PostgresFullTextRetriever") as mock_ret, \
             patch("api.services.faculty_service.find_similar_names", return_value=[]), \
             patch("api.services.faculty_service.suggest_across_directories",
                   return_value=["Jayprakash Sahu (Faculty)"]):
            mock_ret.return_value.retrieve_faculty.return_value = []
            from api.services.faculty_service import search_faculty_db
            res = search_faculty_db("jayprkash")

        assert "Did you mean" in res
        assert "**Jayprakash Sahu (Faculty)**" in res

    def test_faculty_details_returns_did_you_mean_when_no_strict_match(self):
        cursor = MagicMock()
        cursor.fetchone.return_value = None
        cursor.fetchall.return_value = []
        with patch("api.services.faculty_service.db_connection", return_value=_mock_db(cursor)), \
             patch("api.services.faculty_service.find_similar_names", return_value=[]), \
             patch("api.services.faculty_service.suggest_across_directories",
                   return_value=["Jayprakash Sahu (Faculty)"]):
            from api.services.faculty_service import get_faculty_details_db
            res = get_faculty_details_db("jayprkash")

        assert "Did you mean" in res
        assert "**Jayprakash Sahu (Faculty)**" in res

    def test_staff_search_returns_did_you_mean_when_no_strict_match(self):
        with patch("api.services.staff_service.PostgresFullTextRetriever") as mock_ret, \
             patch("api.services.staff_service.find_similar_names", return_value=[]), \
             patch("api.services.staff_service.suggest_across_directories",
                   return_value=["Akash Desai (Staff)"]):
            mock_ret.return_value.retrieve_staff.return_value = []
            from api.services.staff_service import search_staff_db
            res = search_staff_db("aksah desai")

        assert "Did you mean" in res
        assert "**Akash Desai (Staff)**" in res


class TestScholarAndLibraryAndTimetableFallbacks:
    def test_scholar_search_empty_query_boundary(self):
        with patch("api.services.scholar_service.db_connection") as mock_db:
            from api.services.scholar_service import search_scholars
            res = search_scholars("   ")
        mock_db.assert_not_called()
        assert res["results"] == []
        assert res["total_matches"] == 0

    def test_scholar_search_returns_suggestions_on_typo(self):
        cursor = MagicMock()
        cursor.fetchall.return_value = []
        with patch("api.services.scholar_service.db_connection", return_value=_mock_db(cursor)), \
             patch("api.services.scholar_service.find_similar_names", return_value=[]), \
             patch("api.services.scholar_service.suggest_similar_names", return_value=["Rohan Mehta"]):
            from api.services.scholar_service import search_scholars
            res = search_scholars("rohn mehta")

        assert res["results"] == []
        assert res["suggestions"] == ["Rohan Mehta"]
        assert "Did you mean" in res["notice"]

    def test_scholar_search_offset_gt_zero_skips_fuzzy_fallback(self):
        cursor = MagicMock()
        cursor.fetchall.return_value = []
        with patch("api.services.scholar_service.db_connection", return_value=_mock_db(cursor)), \
             patch("api.services.scholar_service.find_similar_names") as mock_fuzzy:
            from api.services.scholar_service import search_scholars
            res = search_scholars("rohn mehta", offset=10)

        mock_fuzzy.assert_not_called()
        assert res["results"] == []

    def test_scholar_get_by_name_returns_suggestions_on_typo(self):
        cursor = MagicMock()
        cursor.fetchone.return_value = None
        with patch("api.services.scholar_service.db_connection", return_value=_mock_db(cursor)), \
             patch("api.services.scholar_service.find_similar_names", return_value=[]), \
             patch("api.services.scholar_service.suggest_similar_names", return_value=["Rohan Mehta"]):
            from api.services.scholar_service import get_scholar_by_id
            res = get_scholar_by_id("rohn mehta")

        assert res["suggestions"] == ["Rohan Mehta"]
        assert "Did you mean" in res["error"]

    def test_library_search_short_query_boundary_raises(self):
        from api.services.library_service import LibraryService
        with pytest.raises(ValueError):
            _run_async(LibraryService().search_books("a"))
        with pytest.raises(ValueError):
            _run_async(LibraryService().search_books("   "))

    def test_library_search_falls_back_to_trigram_similarity(self):
        cursor = MagicMock()
        trgm_row = {
            "acc_no": "1234",
            "title": "Computer Networks",
            "author_editor": "Andrew S. Tanenbaum",
            "place_publisher": "Pearson",
            "year": "2011",
            "isbn": "9780132126953",
        }
        cursor.fetchall.side_effect = [[], [trgm_row]]
        with patch("api.services.library_service.db_connection", return_value=_mock_db(cursor)):
            from api.services.library_service import LibraryService
            res = _run_async(LibraryService().search_books("tanenbum"))

        assert res["fuzzy_match"] is True
        assert "did you mean" in res["notice"].lower()
        assert len(res["results"]) == 1
        assert res["results"][0]["author"] == "Andrew S. Tanenbaum"

    def test_timetable_resolve_faculty_falls_back_to_suggestions(self):
        cursor = MagicMock()
        cursor.fetchall.return_value = []
        with patch("api.services.timetable_service.db_connection", return_value=_mock_db(cursor)), \
             patch("api.services.timetable_service.find_similar_names", return_value=[]), \
             patch("api.services.timetable_service.suggest_similar_names", return_value=["Jayprakash Sahu"]):
            from api.services.timetable_service import resolve_faculty
            matches = resolve_faculty("jayprkash")

        assert matches == ["Jayprakash Sahu"]
