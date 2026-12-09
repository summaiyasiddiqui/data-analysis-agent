import pandas as pd

from agent.context import data_quality_notes


def test_detects_duplicates():
    df = pd.DataFrame({"a": [1, 1, 2]})
    assert any("duplicated" in n for n in data_quality_notes(df))


def test_detects_money_stored_as_text():
    df = pd.DataFrame({"amt": ["$1,200.50", "30.00", "$4,000.00", "55.10"] * 5})
    assert any("amt" in n and "stored as text" in n for n in data_quality_notes(df))


def test_detects_dates_stored_as_text():
    df = pd.DataFrame({"d": ["2025-01-05", "05 Feb 2025", "Mar 07, 2025"] * 5})
    assert any("'d'" in n and "dates stored as text" in n for n in data_quality_notes(df))


def test_detects_case_variants():
    df = pd.DataFrame({"r": ["North", "north", "  NORTH ", "South"] * 5})
    assert any("capitalization" in n for n in data_quality_notes(df))


def test_clean_data_has_no_notes():
    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    assert data_quality_notes(df) == []


def test_detects_currency_prefix_text():
    df = pd.DataFrame({"price": ["Rs 1,200", "Rs. 3,400", "560", "Rs. 90"] * 5})
    notes = data_quality_notes(df)
    assert any("price" in n and "stored as text" in n and "0.12" in n for n in notes)


def test_ids_and_dates_are_not_numbers_stored_as_text():
    df = pd.DataFrame({"cust": ["Customer_01", "Customer_02", "Customer_03"] * 5,
                       "d": ["05 Feb 2025", "06 Mar 2025", "07 Apr 2025"] * 5})
    notes = data_quality_notes(df)
    assert not any("'cust'" in n and "stored as text with" in n for n in notes)
    assert not any("'d'" in n and "numbers stored" in n for n in notes)


def test_extraction_pattern_parses_all_price_formats():
    s = pd.Series(["Rs 1,200", "Rs. 1,200", "1200", "Rs. 1,200.50"])
    nums = s.str.extract(r"(-?\d[\d,]*(?:\.\d+)?)", expand=False).str.replace(",", "", regex=False)
    assert pd.to_numeric(nums).tolist() == [1200.0, 1200.0, 1200.0, 1200.5]


def test_detects_summary_row():
    df = pd.DataFrame({"id": ["A1", "A2", "A3", "TOTAL"], "v": ["1", "2", "3", "6"]})
    assert any("summary" in n and "'id'" in n for n in data_quality_notes(df))


def test_detects_parenthesized_negatives():
    df = pd.DataFrame({"amt": ["(USD 45.00)", "USD 12.00", "$30.00", "(50.00)"] * 5})
    assert any("amt" in n and "NEGATIVE" in n for n in data_quality_notes(df))


def test_detects_flag_variants():
    df = pd.DataFrame({"paid": ["Yes", "Y", "No", "n"] * 5})
    assert any("yes/no flag" in n for n in data_quality_notes(df))