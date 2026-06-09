import sys
import pathlib
import pytest
from typeguard import TypeCheckError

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
                "label": 2,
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
                "label": 2,
                "description": "Test pattern 2",
                "occurrence": "FREQUENT"
            }

    similarity = compare_patterns(pattern_1, pattern_2)
    assert similarity == 1.0

def test_compare_patterns_different_patterns_same_label():

    pattern_1 = {
                "features": {
                    "feature_1": {
                        "min": 50,
                        "max": 70
                    },
                    "feature_2": "A",
                    "feature_3": ["X", "Y", "Z"]
                },
                "label": 2,
                "description": "Test pattern 1",
                "occurrence": "FREQUENT"
            }
    pattern_2 = {
                "features": {
                    "feature_1": {
                        "min": 30,
                        "max": 40
                    },
                    "feature_2": "B",
                    "feature_3": ["W", "V"]
                },
                "label": 2,
                "description": "Test pattern 2",
                "occurrence": "INFREQUENT"
            }

    similarity = compare_patterns(pattern_1, pattern_2)
    assert pytest.approx(similarity) == pytest.approx(0.2)

def test_compare_patterns_zero_range():

    pattern_1 = {
                "features": {
                    "feature_1": {
                        "min": 50,
                        "max": 50
                    }
                },
                "label": 2,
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
                "label": 2,
                "description": "Test pattern 2",
                "occurrence": "FREQUENT"
            }
    
    similarity = compare_patterns(pattern_1, pattern_2)
    # 0.2 for same features, 0.1 for occurrence
    assert pytest.approx(similarity) == pytest.approx(0.3)

def test_compare_patterns_different_label():
    pattern_1 = {
                "features": {
                    "feature_1": {
                        "min": 50,
                        "max": 70
                    },
                    "feature_2": "A",
                    "feature_3": ["X", "Y", "Z"]
                },
                "label": 2,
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
                "label": 1,
                "description": "Test pattern 2",
                "occurrence": "FREQUENT"
            }

    similarity = compare_patterns(pattern_1, pattern_2)
    assert similarity == 0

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
                "label": 2,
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
                "label": 2,
                "description": "Test pattern 2",
                "occurrence": "FREQUENT"
            }

    similarity = compare_patterns(pattern_1, pattern_2)
    assert 0 < similarity < 1.0

def test_compare_patterns_invalid_occurrence():
    pattern_1 = {
                "features": {
                    "feature_1": {
                        "min": 50,
                        "max": 70
                    },
                    "feature_2": "A",
                    "feature_3": ["X", "Y", "Z"]
                },
                "label": 2,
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
                "label": 2,
                "description": "Test pattern 2",
                "occurrence": "INVALID"
            }

    with pytest.raises(TypeCheckError) as exc:
        compare_patterns(pattern_1, pattern_2)
    assert "is not any of ('FREQUENT', 'INFREQUENT')" in str(exc.value)

def test_compare_patterns_no_common_features():
    pattern_1 = {
                "features": {
                    "feature_1": {
                        "min": 50,
                        "max": 70
                    }
                },
                "label": 2,
                "description": "Test pattern 1",
                "occurrence": "FREQUENT"
            }
    pattern_2 = {
                "features": {
                    "feature_2": "A"
                },
                "label": 2,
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
                "label": 2,
                "description": "Test pattern 1",
                "occurrence": "FREQUENT"
            }
    pattern_2 = {
                "features": {
                    "feature_1": ["A", "B", "C"]
                },
                "label": 2,
                "description": "Test pattern 2",
                "occurrence": "INFREQUENT"
            }
    similarity = compare_patterns(pattern_1, pattern_2)
    assert pytest.approx(similarity) == pytest.approx(0.2)

def test_compare_patterns_empty_features():
    pattern_1 = {
                "features": {},
                "label": 2,
                "description": "Test pattern 1",
                "occurrence": "FREQUENT"
            }
    pattern_2 = {
                "features": {},
                "label": 2,
                "description": "Test pattern 2",
                "occurrence": "INFREQUENT"
            }
    with pytest.raises(ValueError) as exc:
        compare_patterns(pattern_1, pattern_2)
    assert "Empty sets are not valid" in str(exc.value)
