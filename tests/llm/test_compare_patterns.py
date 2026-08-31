import sys
import pathlib
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from curatedata.llm.compare_patterns import compare_patterns

################################
#    Compare Patterns tests    #
################################

def test_compare_patterns_identical_patterns():

    pattern_1 = {
                "features": {
                    "feature_1": {
                        "min": 50,
                        "max": 70
                    },
                    "feature_2": "A",
                    "feature_3": ["X", "Y", "Z"]
                },
                "description": "Test pattern 1",
                "occurrence": "FREQUENT"
            }
    pattern_2 = {
                "features": {
                    "feature_1": {
                        "min": 50,
                        "max": 70
                    },
                    "feature_2": "A",
                    "feature_3": ["X", "Y", "Z"]
                },
                "description": "Test pattern 2",
                "occurrence": "FREQUENT"
            }

    similarity = compare_patterns(pattern_1, pattern_2)
    assert similarity == 1.0

def test_compare_patterns_zero_range():

    pattern_1 = {
                "features": {
                    "feature_1": {
                        "min": 50,
                        "max": 50
                    }
                },
                "description": "Test pattern 1",
                "occurrence": "FREQUENT"
            }
    pattern_2 = {
                "features": {
                    "feature_1": {
                        "min": 50,
                        "max": 50
                    }
                },
                "description": "Test pattern 2",
                "occurrence": "FREQUENT"
            }
    
    with pytest.raises(ValueError) as exc:
        compare_patterns(pattern_1, pattern_2)
    assert "Empty ranges are not valid." in str(exc.value)

def test_compare_patterns_partially_similar_patterns():
    pattern_1 = {
                "features": {
                    "feature_1": {
                        "min": 50,
                        "max": 70
                    },
                    "feature_2": "A",
                    "feature_3": ["X", "Y", "Z"]
                },
                "description": "Test pattern 1",
                "occurrence": "FREQUENT"
            }
    pattern_2 = {
                "features": {
                    "feature_1": {
                        "min": 60,
                        "max": 80
                    },
                    "feature_2": "A",
                    "feature_3": ["X", "Y"]
                },
                "description": "Test pattern 2",
                "occurrence": "FREQUENT"
            }

    similarity = compare_patterns(pattern_1, pattern_2)
    assert 0 < similarity < 1.0

def test_compare_patterns_no_common_features():
    pattern_1 = {
                "features": {
                    "feature_1": {
                        "min": 50,
                        "max": 70
                    }
                },
                "description": "Test pattern 1",
                "occurrence": "FREQUENT"
            }
    pattern_2 = {
                "features": {
                    "feature_2": "A"
                },
                "description": "Test pattern 2",
                "occurrence": "INFREQUENT"
            }

    similarity = compare_patterns(pattern_1, pattern_2)
    assert similarity == 0

def test_compare_patterns_different_feature_types():
    pattern_1 = {
                "features": {
                    "feature_1": {
                        "min": 50,
                        "max": 70
                    }
                },
                "description": "Test pattern 1",
                "occurrence": "FREQUENT"
            }
    pattern_2 = {
                "features": {
                    "feature_1": ["A", "B", "C"]
                },
                "description": "Test pattern 2",
                "occurrence": "FREQUENT"
            }
    similarity = compare_patterns(pattern_1, pattern_2)
    assert pytest.approx(similarity) == pytest.approx(0)

def test_compare_patterns_empty_features():
    pattern_1 = {
                "features": {},
                "description": "Test pattern 1",
                "occurrence": "FREQUENT"
            }
    pattern_2 = {
                "features": {},
                "description": "Test pattern 2",
                "occurrence": "INFREQUENT"
            }
    with pytest.raises(ValueError) as exc:
        compare_patterns(pattern_1, pattern_2)
    assert "Empty sets are not valid." in str(exc.value)
