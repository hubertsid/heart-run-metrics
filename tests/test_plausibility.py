"""The plausibility check gives the same results as heartsystem-web (heartweb/plausibility.py)."""
import pandas as pd

from heart_metrics.metrics import apply_plausibility
from heart_metrics.plausibility import check

# Points (x, y, z in mm) and results computed with the heartsystem-web implementation.
WEB_RESULTS = [{"points": {"1": [7.0, -18.28571428571428, 19.0], "2": [-21.0, -3.2857142857142776, 54.0], "3": [-17.0, 16.714285714285722, 33.0], "4": [-17.0, 24.71428571428572, -37.0], "6": [-1.0, -10.285714285714278, -16.0], "7": [7.0, 12.714285714285722, -16.0], "8": [42.0, -22.28571428571428, -37.0]}, "state": "ok", "scores": {"HLHS": 0.93, "control": 2.89}, "suspects": []}, {"points": {"1": [4.285714285714278, -12.285714285714292, 17.142857142857146], "2": [-6.714285714285722, 8.714285714285708, 41.142857142857146], "3": [-2.7142857142857224, 19.714285714285708, 23.142857142857142], "4": [-10.714285714285722, 19.714285714285708, -24.85714285714285], "6": [-2.7142857142857224, -12.285714285714292, -12.857142857142854], "7": [-6.714285714285722, 3.714285714285708, -12.857142857142854], "8": [25.28571428571428, -27.28571428571429, -30.85714285714285]}, "state": "ok", "scores": {"HLHS": 1.4, "control": 2.49}, "suspects": []}, {"points": {"1": [7.0, -18.28571428571428, 99.0], "2": [-21.0, -3.2857142857142776, 54.0], "3": [-17.0, 16.714285714285722, 33.0], "4": [-17.0, 24.71428571428572, -37.0], "6": [-1.0, -10.285714285714278, -16.0], "7": [7.0, 12.714285714285722, -16.0], "8": [42.0, -22.28571428571428, -37.0]}, "state": "strong", "scores": {"HLHS": 5.39, "control": 11.1}, "suspects": ["1", "6", "7"]}, {"points": {"1": [4.285714285714278, -12.285714285714292, 4.2857142857142865], "2": [-6.714285714285722, 8.714285714285708, 10.285714285714286], "3": [-2.7142857142857224, 19.714285714285708, 5.785714285714286], "4": [-10.714285714285722, 19.714285714285708, -6.214285714285713], "6": [-2.7142857142857224, -12.285714285714292, -3.2142857142857135], "7": [-6.714285714285722, 3.714285714285708, -3.2142857142857135], "8": [25.28571428571428, -27.28571428571429, -7.714285714285713]}, "state": "strong", "scores": {"HLHS": 4.48, "control": 5.94}, "suspects": ["8", "4", "7"]}]


def test_same_results_as_web_app():
	for case in WEB_RESULTS:
		result = check(case["points"])
		assert result["plausibility_state"] == case["state"]
		assert round(result["plausibility_score_hlhs"], 2) == case["scores"]["HLHS"]
		assert round(result["plausibility_score_control"], 2) == case["scores"]["control"]
		assert result["plausibility_suspects"].split(",")[:len(case["suspects"])] == case["suspects"] or not case["suspects"]


def test_axis_order_does_not_matter():
	case = WEB_RESULTS[2]
	swapped = {l: [p[2], p[1], p[0]] for l, p in case["points"].items()}
	assert check(swapped)["plausibility_state"] == case["state"]


def test_missing_points_are_unavailable():
	assert check({"1": [0, 0, 0]})["plausibility_state"] == "unavailable"


def test_unusual_configuration_makes_classification_unreliable():
	classifications = pd.DataFrame([dict(analysis_id="a", reliable=True, unreliable_reasons=""),
		dict(analysis_id="b", reliable=True, unreliable_reasons="")])
	plausibility = pd.DataFrame([dict(analysis_id="a", source="consensus", plausibility_state="strong"),
		dict(analysis_id="b", source="consensus", plausibility_state="ok")])
	out = apply_plausibility(classifications, plausibility).set_index("analysis_id")
	assert not out.loc["a", "reliable"] and "plausibility=strong" in out.loc["a", "unreliable_reasons"]
	assert out.loc["b", "reliable"]
