"""Tests for citation extraction from quote text."""

from consensus.summarise.citations import extract_external_references


def test_extract_url():
    text = "See https://example.com/page for details."
    assert extract_external_references(text) == ("https://example.com/page",)


def test_extract_http_url():
    text = "At http://old-site.org/doc there is info."
    assert extract_external_references(text) == ("http://old-site.org/doc",)


def test_extract_doi():
    text = "Published as 10.1234/some.paper.2023 in Nature."
    assert extract_external_references(text) == ("10.1234/some.paper.2023",)


def test_doi_in_url_not_duplicated():
    text = "See https://doi.org/10.1234/foo for the paper."
    refs = extract_external_references(text)
    assert len(refs) == 1
    assert refs[0] == "https://doi.org/10.1234/foo"


def test_extract_bracketed_ref():
    text = "As noted by [Smith, 2020] this is important."
    assert extract_external_references(text) == ("[Smith, 2020]",)


def test_extract_bracketed_et_al():
    text = "According to [Johnson et al., 2019] the effect is clear."
    assert extract_external_references(text) == ("[Johnson et al., 2019]",)


def test_extract_parenthetical_ref():
    text = "The effect is well-documented (Garcia, 2021)."
    assert extract_external_references(text) == ("(Garcia, 2021)",)


def test_extract_parenthetical_et_al():
    text = "Prior work (Lee et al., 2018) confirms this."
    assert extract_external_references(text) == ("(Lee et al., 2018)",)


def test_mixed_references():
    text = (
        "See https://example.com and 10.5678/ref.2022 "
        "as noted by [Adams, 2017] and (Baker et al., 2020)."
    )
    refs = extract_external_references(text)
    assert "https://example.com" in refs
    assert "10.5678/ref.2022" in refs
    assert "[Adams, 2017]" in refs
    assert "(Baker et al., 2020)" in refs
    assert len(refs) == 4


def test_empty_string():
    assert extract_external_references("") == ()


def test_no_matches():
    assert extract_external_references("This is plain text with no references.") == ()


def test_url_trailing_period():
    text = "See https://example.com/page."
    assert extract_external_references(text) == ("https://example.com/page",)


def test_url_trailing_comma():
    text = "at https://example.com/page, and"
    assert extract_external_references(text) == ("https://example.com/page",)


def test_bracketed_ref_year_suffix():
    text = "As noted by [Smith, 2020a] this matters."
    assert extract_external_references(text) == ("[Smith, 2020a]",)


def test_wikipedia_url_with_parentheses():
    text = "See https://en.wikipedia.org/wiki/Thing_(concept) for more."
    assert extract_external_references(text) == (
        "https://en.wikipedia.org/wiki/Thing_(concept)",
    )


def test_wikipedia_url_nested_parentheses():
    text = "Ref: https://en.wikipedia.org/wiki/Delphi_(methodology) is relevant."
    refs = extract_external_references(text)
    assert refs == ("https://en.wikipedia.org/wiki/Delphi_(methodology)",)


def test_bare_citation_et_al():
    text = "As shown by Levine et al. 2017 the method works."
    assert "Levine et al. 2017" in extract_external_references(text)


def test_bare_citation_single_author():
    text = "Smith 2020 demonstrated this effect."
    assert "Smith 2020" in extract_external_references(text)


def test_bare_citation_two_authors():
    text = "Johnson and Lee 2019 found evidence."
    assert "Johnson and Lee 2019" in extract_external_references(text)


def test_bare_citation_no_false_positive_lowercase_prefix():
    text = "the 2020 report was clear."
    assert extract_external_references(text) == ()


def test_bare_citation_no_false_positive_section():
    text = "Section 2024 covers this topic."
    assert extract_external_references(text) == ()


def test_bare_citation_no_false_positive_year_only():
    text = "in 2023 we found results."
    assert extract_external_references(text) == ()


def test_deduplication():
    text = "Visit https://example.com and again https://example.com"
    assert extract_external_references(text) == ("https://example.com",)
