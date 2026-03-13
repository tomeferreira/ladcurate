import sys
import pathlib
import plotly.graph_objects as go

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))

from curatedata.visualisation.plot import performance_comparison, pareto_curve


######################################
#    Performance Comparison tests    #
######################################

def test_performance_comparison_returns_bar_figure():
    scores = {"model_a": 0.8, "model_b": 0.95}
    fig = performance_comparison(scores, "Model", "Score")

    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1
    assert fig.data[0].type == "bar"
    assert list(fig.data[0].x) == ["model_a", "model_b"]
    assert list(fig.data[0].y) == [0.8, 0.95]

#############################
#    Pareto Curver tests    #
#############################

def test_pareto_curve_traces_and_cumulative_percentage():
    scores = {"a": 10, "b": 30, "c": 60}
    fig = pareto_curve(scores, "Category", "Value")

    assert isinstance(fig, go.Figure)
    # expecting: bar (scores), scatter (cumulative), scatter (80% line)
    assert len(fig.data) == 3

    types = [t.type for t in fig.data]
    assert "bar" in types
    assert types.count("scatter") == 2

    # cumulative % trace should end at 100
    cum_trace = next(t for t in fig.data if "Cumulative" in (t.name or ""))
    cum_y = [float(v) for v in cum_trace.y]
    assert round(cum_y[-1], 6) == 100.0

    # layout should include a secondary y-axis
    assert hasattr(fig.layout, "yaxis2")
