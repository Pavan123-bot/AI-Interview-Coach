import pytest
from coach import taxonomy, taxonomy_adapters as ta


@pytest.fixture
def onet_dir(tmp_path):
    (tmp_path / "Technology Skills.txt").write_text(
        "O*NET-SOC Code\tExample\tCommodity Code\tCommodity Title\tHot Technology\tIn Demand\n"
        "15-2051.00\tPython\t43232107\tObject or component oriented development software\tY\tY\n"
        "15-2051.00\tZyxwv Analytics Suite\t43232304\tData base user interface and query software\tY\tN\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def esco_dir(tmp_path):
    (tmp_path / "skills_en.csv").write_text(
        "conceptType,conceptUri,skillType,reuseLevel,preferredLabel,altLabels,description\n"
        'KnowledgeSkillCompetence,http://data.europa.eu/esco/skill/1,skills,sector-specific,machine learning,"ML\nstatistical learning",desc\n'
        'KnowledgeSkillCompetence,http://data.europa.eu/esco/skill/2,skills,sector-specific,use zyxwv reporting tool,,desc\n', encoding="utf-8")
    return tmp_path


def test_missing_files_change_nothing(tmp_path):
    assert ta.discover(tmp_path) == []
    n = len(taxonomy.SKILLS)
    assert ta.apply([]) == dict(sources=[], aliases_added=0, skills_added=0)
    assert len(taxonomy.SKILLS) == n
    assert not ta.ONetTaxonomy(tmp_path).available() and not ta.EscoTaxonomy(tmp_path).available()


def test_onet_reads_documented_layout(onet_dir):
    e = ta.ONetTaxonomy(onet_dir).entries()
    assert {x.label for x in e} == {"Python", "Zyxwv Analytics Suite"}
    assert e[0].group and e[0].source == "O*NET"


def test_esco_reads_labels_and_alt_labels(esco_dir):
    e = ta.EscoTaxonomy(esco_dir).entries()
    assert e[0].label == "machine learning" and e[0].aliases == ["ML", "statistical learning"]


def test_esco_bad_columns(tmp_path):
    (tmp_path / "skills_en.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        ta.EscoTaxonomy(tmp_path).entries()


def test_apply_adds_aliases_and_optionally_new_skills(esco_dir, onet_dir):
    try:
        s = ta.apply([ta.EscoTaxonomy(esco_dir)])
        assert s["skills_added"] == 0
        assert "machine learning" in taxonomy.extract_skills("I studied statistical learning methods")
        s2 = ta.apply([ta.ONetTaxonomy(onet_dir)], add_new=True)
        assert s2["skills_added"] >= 1 and "zyxwv analytics suite" in taxonomy.SKILLS
    finally:       # keep the global taxonomy clean for other tests
        for k in ("zyxwv analytics suite",):
            taxonomy.SKILLS.pop(k, None)
        for a in [a for a, c in taxonomy.ALIAS_TO_SKILL.items() if a in ("statistical learning", "zyxwv analytics suite")]:
            taxonomy.ALIAS_TO_SKILL.pop(a, None)
        taxonomy._PATTERNS[:] = [p for p in taxonomy._PATTERNS if p[2] not in ("statistical learning", "zyxwv analytics suite")]


def test_status_reports_default():
    assert "built-in" in ta.status()["default"]
