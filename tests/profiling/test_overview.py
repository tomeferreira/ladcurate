import pandas as pd
import json

from src.curatedata.profiling.overview import get_ydataprofiling_report_summary

#######################################
# YDataProfilinh Report Summary Tests #
#######################################

def test_ydataprofiling_report_summary():
    data = {
        'A': [1, 2, 3, 4, 5],
        'B': ['a', 'b', 'c', 'd', 'e'],
        'C': [10.5, 20.5, 30.5, 40.5, 50.5]
    }
    df = pd.DataFrame(data)

    _, report_summary = get_ydataprofiling_report_summary(df)

    assert isinstance(report_summary, str)

    report_dict = json.loads(report_summary)

    assert "variables" in report_dict
    assert "correlations" in report_dict
    assert "alerts" in report_dict

    assert set(report_dict["variables"].keys()) == {"A", "B", "C"}
