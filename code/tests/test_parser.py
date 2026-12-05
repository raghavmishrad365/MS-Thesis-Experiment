import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from thesis.classifier import DRY_BEAN_FEATURES, ONLINE_SHOPPERS_FEATURES  # noqa: E402
from thesis.parser import LabelParser, NarrativeParser, normalise  # noqa: E402

P = NarrativeParser("online_shoppers", ONLINE_SHOPPERS_FEATURES)


def test_exact_format():
    text = ("1. PageValues: decreases because the pages had no value.\n"
            "2. Month: increases because November sells.\n"
            "3. ExitRates: decreases because visitors left.\n"
            "4. ProductRelated_Duration: increases because they browsed for long.\n"
            "5. VisitorType: increases because returning visitors buy.")
    r = P.parse(text)
    assert r.format_ok and r.n_items == 5 and r.n_named == 5 and r.n_recognised == 5
    assert r.drivers == ["PageValues", "Month", "ExitRates", "ProductRelated_Duration", "VisitorType"]
    assert r.directions["PageValues"] == -1 and r.directions["Month"] == 1


def test_markdown_bold_and_spaces_and_dashes():
    text = ("1. **Page Values** - lowers the chance\n"
            "2. Product related duration \u2013 raises it\n"
            "3. Exit rate: reduces the likelihood")
    r = P.parse(text)
    assert r.drivers == ["PageValues", "ProductRelated_Duration", "ExitRates"]
    assert r.directions == {"PageValues": -1, "ProductRelated_Duration": 1, "ExitRates": -1}


def test_invented_feature_is_named_but_unrecognised():
    text = "1. PageValues: increases because x\n2. Customer loyalty: increases because y"
    r = P.parse(text)
    assert r.format_ok and r.n_named == 2 and r.n_recognised == 1
    assert r.unrecognised == ["Customer loyalty"]


def test_duplicates_keep_first_position():
    text = "1. PageValues: increases\n2. Month: decreases\n3. PageValues: decreases"
    r = P.parse(text)
    assert r.drivers == ["PageValues", "Month"] and r.duplicates == 1 and r.directions["PageValues"] == 1


def test_prose_only_fails_format():
    r = P.parse("The visitor left quickly, so no purchase was likely.")
    assert not r.format_ok and r.n_items == 0


def test_line_without_direction_counts_as_named_not_as_item():
    text = "1. PageValues: the pages were worthless\n2. Month: increases because it is November"
    r = P.parse(text)
    assert r.n_items == 1 and r.n_named == 2 and "PageValues" not in r.directions


def test_parenthetical_value_and_prefix_words():
    text = "1. The PageValues feature (0.0) strongly decreases the likelihood\n2. VisitorType is Returning_Visitor, which increases the likelihood"
    r = P.parse(text)
    assert r.drivers == ["PageValues", "VisitorType"] and r.directions == {"PageValues": -1, "VisitorType": 1}


def test_dry_bean_aliases():
    p = NarrativeParser("dry_bean", DRY_BEAN_FEATURES)
    r = p.parse("1. Aspect ratio: increases\n2. Shape Factor 1: decreases\n3. Equivalent diameter: increases")
    assert r.drivers == ["AspectRation", "ShapeFactor1", "EquivDiameter"]


def test_normalise():
    assert normalise("Product-Related_Duration ") == "productrelatedduration"


def test_label_parser_binary():
    lp = LabelParser(["Purchase", "No purchase"])
    assert lp.parse("No purchase")["label"] == "No purchase"
    assert lp.parse("Answer: purchase.")["label"] == "Purchase"
    assert lp.parse("Purchase or No purchase")["format_ok"] is False
    assert lp.parse("")["format_ok"] is False


def test_label_parser_multiclass():
    lp = LabelParser(["BARBUNYA", "BOMBAY", "CALI", "DERMASON", "HOROZ", "SEKER", "SIRA"])
    assert lp.parse("The bean is DERMASON.")["label"] == "DERMASON"
    assert lp.parse("SIRA or DERMASON")["format_ok"] is False


def test_label_parser_answer_line_and_fallbacks():
    lp = LabelParser(["Purchase", "No purchase"])
    r = lp.parse("Prediction: No purchase\n\nThe session shows interest but a purchase is unlikely.")
    assert r["format_ok"] and r["label"] == "No purchase" and r["rule"] == "answer_line"
    r = lp.parse("**Prediction:** Purchase")
    assert r["label"] == "Purchase"
    r = lp.parse('"No purchase"\n\nThe prediction of a purchase cannot be made without a model.')
    assert r["format_ok"] and r["label"] == "No purchase" and r["rule"] == "first_line_with_single_label"
    r = lp.parse("Prediction: Purchase or No purchase")
    assert not r["format_ok"]
    r = lp.parse("It is hard to say. Purchase and No purchase are both possible.")
    assert not r["format_ok"]
