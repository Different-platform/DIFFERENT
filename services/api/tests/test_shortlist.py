"""Candidate shortlist rules (rag/shortlist.py)."""

from __future__ import annotations

from services.api.domain import Hit
from services.api.rag import shortlist


def _hit(name: str, year: int = 2023, years=()) -> Hit:
    return Hit(
        variable_name=name, survey_year=year, page=7, similarity=0.5,
        section_name="Social Support", description=f"about {name}",
        question_text=f"question {name}", years_available=list(years),
    )


JUDGED = [_hit("SOCSCLPAR_A"), _hit("SUPPORT_A", 2021, (2020, 2021)), _hit("MARSTAT_A"),
          _hit("LSATIS4_A"), _hit("PHQ42_A"), _hit("SEX_A")]


def test_related_shows_the_pick_first_then_other_candidates_up_to_five():
    group = shortlist.build_group("loneliness", "RELATED", [JUDGED[1]], JUDGED)
    data = group.to_dict()
    names = [c["variable_name"] for c in data["candidates"]]
    assert names == ["SUPPORT_A", "SOCSCLPAR_A", "MARSTAT_A", "LSATIS4_A", "PHQ42_A"]
    assert [c["chosen"] for c in data["candidates"]] == [True, False, False, False, False]
    first = data["candidates"][0]
    assert first["years"] == [2020, 2021]
    assert first["question_text"] == "question SUPPORT_A"
    assert first["section"] == "Social Support"


def test_absent_never_gets_a_shortlist():
    assert shortlist.build_group("gambling", "ABSENT", [], JUDGED) is None


def test_measured_with_one_clear_pick_gets_no_shortlist():
    assert shortlist.build_group("veteran", "MEASURED", [JUDGED[0]], JUDGED) is None


def test_measured_with_several_picks_marks_each():
    fds = [_hit("FDSCAT4_A"), _hit("FDSCAT3_A"), _hit("FDSRUNOUT_A")]
    group = shortlist.build_group("food insecurity", "MEASURED", fds[:2], fds)
    assert [(c["variable_name"], c["chosen"]) for c in group.to_dict()["candidates"]] == [
        ("FDSCAT4_A", True), ("FDSCAT3_A", True), ("FDSRUNOUT_A", False)
    ]


def test_only_variables_the_judge_saw_and_no_flags_or_repeats():
    judged = [_hit("A_A", 2021), _hit("A_A", 2022), _hit("LSROTATE_FLG"), _hit("B_A")]
    invented = _hit("NOT_SHOWN_A")
    group = shortlist.build_group("q", "RELATED", [invented, judged[0]], judged)
    assert [c["variable_name"] for c in group.to_dict()["candidates"]] == ["A_A", "B_A"]
    assert group.chosen == {"A_A"}


def test_a_list_of_one_is_not_sent():
    assert shortlist.build_group("q", "RELATED", [JUDGED[0]], JUDGED[:1]) is None


def test_sql_prompt_names_the_chosen_variables():
    from services.api.rag import sql_gen

    prompt = sql_gen.build_prompt("q", [], 2023, prefer=["ANXFREQ_A", "K6SPD_A"])
    assert "are: ANXFREQ_A, K6SPD_A. Use these columns" in prompt
    assert "chosen" not in sql_gen.build_prompt("q", [], 2023)
