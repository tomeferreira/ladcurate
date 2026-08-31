import sys
import pathlib
import plotly.graph_objects as go

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from curatedata.plotting.patterns import plot_pattern_ranges

#######################
# Plot Patterns tests #
#######################

def test_plot_patterns_with_categorical_and_numerical_data():
    data = [
        {
            "description": "Pattern 1", 
            "features": {"feature1": {"min": 1, "max": 5}, "feature2": ["A", "B"]},
            "occurrence": "FREQUENT"
        },
        {
            "description": "Pattern 2",
            "features": {"feature1": {"min": 2, "max": 6}, "feature2": ["B", "C"]},
            "occurrence": "INFREQUENT"
        }
    ]
    fig = plot_pattern_ranges(data, labels=["Pattern 1", "Pattern 2"])

    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0
