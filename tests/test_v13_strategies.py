import copy, importlib.util, json
from pathlib import Path
import pandas as pd, pytest
R = Path(__file__).resolve().parents[1]
s = importlib.util.spec_from_file_location("strategies_v13", R / "scripts/v13/strategies.py"); S = importlib.util.module_from_spec(s); s.loader.exec_module(S)
T = json.loads((R / "qual/strategies_template.json").read_text()); N = "EXAMPLE national rules"


def test_template_loads(): assert list(S.load(R / "qual/strategies_template.json")) == [N]


def test_missing_file_gives_no_rules(tmp_path): assert S.load(tmp_path / "x.json") == {}


@pytest.mark.parametrize("change,message", [
    (lambda z: z["conditions"][0].update(variable="cost"), "unknown variable"), (lambda z: z["conditions"][0].update(op=">"), "`op`"),
    (lambda z: z["conditions"][1].update(value=["coal"]), "not allowed"), (lambda z: z["conditions"][1].update(op=">=", value="wood"), "no order"),
    (lambda z: z["conditions"][0].update(point=3), "unknown field"), (lambda z: z["conditions"][0].update(points=0.5), "whole number"),
    (lambda z: z["conditions"].pop(0), "no condition applies to Bulgaria"), (lambda z: z.update(source_doc_id="XX9"), "corpus"), (lambda z: z.update(countries=["spain"]), "countries"),
    (lambda z: z["conditions"][2].update(all=[{"variable": "H3", "op": "<=", "value": 2}]), "at least two")])
def test_errors_are_reported_and_stop_the_run(change, message, tmp_path):
    z = copy.deepcopy(T); change(z["strategies"][N]); f = tmp_path / "s.json"; f.write_text(json.dumps(z))
    with pytest.raises(SystemExit, match=message): S.load(f)


def test_scores():
    g = pd.DataFrame({"country": ["Italy", "Italy", "Italy", "Spain"], "income_bracket": [3, 2, 3, 1], "children_count": [4, 0, None, 5]})
    spec = {"countries": ["Italy"], "conditions": [{"all": [{"variable": "income_bracket", "op": "<=", "value": 3}, {"variable": "children_count", "op": ">=", "value": 4}], "points": 2}, {"variable": "income_bracket", "op": "<=", "value": 2}]}
    assert S.rule_score(g, spec).tolist() == [197, 98, -3, -1]
