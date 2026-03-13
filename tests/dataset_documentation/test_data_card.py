import sys
import pathlib
import json
import os
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from curatedata.dataset_documentation.data_card import DataCard


class DummyStats:
    def __init__(self):
        self.n_rows = 10
        self.n_features = 3
        self.n_classes = 2
        self.missing_values_count = 1
        self.missing_values_percentage = 10.0
        self.duplicate_rows_count = 0
        self.duplicate_rows_percentage = 0.0
        self.complexity_metrics = {"metric1": 0.123}
        self.feature_types = {"f1": "numeric", "f2": "categorical"}
        self.missing_values_count_per_feature = {"f1": 0, "f2": 1}
        self.missing_values_percentage_per_feature = {"f1": 0.0, "f2": 10.0}
        self.categorical_summary = {"f2": {"Mode": "A"}}
        self.numeric_summary = {"f1": {"count": 10, "mean": 1.234, "std": 0.1, "min": 0, "25%": 0.25, "50%": 0.5, "75%": 0.75, "max": 2}}


def test_create_card_uses_template():
    _ = DataCard("test")

    assert os.path.exists(os.path.join("output","data_card_test.md"))


def test_formatters_and_update_overview_and_missing_and_context(tmp_path, monkeypatch):
    template = tmp_path / "template.md"
    template.write_text("GS: {{ general_statistics }}\nCTX: {{ context }}")

    card = DataCard("myds", card_path=str(template), save_path=str(tmp_path))

    dummy = DummyStats()
    monkeypatch.setattr("curatedata.dataset_documentation.data_card.fetch_statistics", lambda dataset, target: dummy)

    # Call update_overview and ensure stats and info fields are populated
    df = pd.DataFrame(None)
    card.update_overview(df, "label")
    assert card.stats is dummy
    assert card.info.general_statistics
    assert card.info.complexity_statistics
    assert card.info.feature_statistics

    # Test update_missing_data: create a small results JSON file
    results = {"dataset": "bccoimbra.csv",
                "imputers": ["MICE"],
                "classifiers": ["Logistic Regression"],
                "best_imputer": "MICE",
                "avg_scores": {"MICE": {"Logistic Regression": 0.6}},
                "mean_scores_per_imputer": {"MICE": 0.6},
                "mae_scores": {"MICE": 0.07}
    }
    results_file = tmp_path / "results.json"
    results_file.write_text(json.dumps(results))

    # Ensure stats exists for missing formatting
    card.stats = dummy
    card.update_missing_data(str(results_file), "pareto.png", "perf.png")
    assert "MICE" in card.info.imputation_methods
    assert "Pareto Curve" in card.info.method_comparison

    # Test update_context_checking and formatting
    pattern_results = {
        "p1": {
            "occurrence": "COMMON",
            "count": 1,
            "percentage": 10.0,
            "count_not_label": 2,
            "accuracy": 50.0,
            "features": {"f1": "A"},
            "matching_rows": [{"a": 1, "b": 2}]
        }
    }

    card.update_context_checking(pattern_results)
    assert "Count" in card.info.context
    assert "Matching Rows" in card.info.context


def test_render_writes_rendered_file(tmp_path):
    template = tmp_path / "tpl.md"
    template.write_text("""G: {{ general_statistics }}\n \
                        F: {{ feature_statistics }}\nC: {{ context }}""")

    card = DataCard("x", card_path=str(template), save_path=str(tmp_path))
    card.info.general_statistics = "GEN"
    card.info.feature_statistics = "FEAT"
    card.info.missing_count_per_feature = "MISS"
    card.info.imputation_methods = "IMPS"
    card.info.method_comparison = "COMP"
    card.info.context = "CTX"

    card.render()
    content = template.read_text(encoding="utf-8")
    assert "GEN" in content
    assert "FEAT" in content
    assert "CTX" in content

def test_uncommon_pattern_formatting():
    card = DataCard("x", card_path="template.md", save_path="output")
    pattern_info = {
        "occurrence": "UNCOMMON",
        "count": 1,
        "percentage": 10.0,
        "count_not_label": 2,
        "accuracy": 50.0,
        "features": {"f1": "A"},
        "matching_rows": [{"a": 1, "b": 2}]
    }

    card.update_context_checking({"p1": pattern_info})

    assert "Count" in card.info.context
    assert "Matching Rows" in card.info.context
    assert "UNCOMMON" in card.info.context

def test_rare_pattern_formatting():
    card = DataCard("x", card_path="template.md", save_path="output")
    pattern_info = {
        "occurrence": "RARE",
        "count": 1,
        "percentage": 10.0,
        "count_not_label": 2,
        "accuracy": 50.0,
        "features": {"f1": "A"},
        "matching_rows": [{"a": 1, "b": 2}]
    }

    card.update_context_checking({"p1": pattern_info})

    assert "Count" in card.info.context
    assert "Matching Rows" in card.info.context
    assert "RARE" in card.info.context

def test_unknown_occurrence_pattern_formatting():
    card = DataCard("x", card_path="template.md", save_path="output")
    pattern_info = {
        "occurrence": "UNKNOWN",
        "count": 1,
        "percentage": 10.0,
        "count_not_label": 2,
        "accuracy": 50.0,
        "features": {"f1": "A"},
        "matching_rows": [{"a": 1, "b": 2}]
    }

    try:
        card.update_context_checking({"p1": pattern_info})
    except ValueError as e:
        assert str(e) == "Unknown occurrence type: UNKNOWN"
