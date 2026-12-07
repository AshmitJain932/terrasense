"""Colab notebooks: every notebook that trains or benchmarks must first prepare the OSCD data it reads."""

import json
import pathlib

NB = pathlib.Path(__file__).resolve().parents[2] / "notebooks"


def test_notebooks_prepare_oscd_before_training():
    for path in sorted(NB.glob("*.ipynb")):
        code = "\n".join(
            "".join(c["source"]) for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code"
        )
        if "train_change_models.py" in code or "run_benchmarks.py" in code:
            assert "prepare_oscd.py" in code, f"{path.name} trains on OSCD but never prepares it"
            assert code.index("prepare_oscd.py") < code.index("train_change_models.py"), path.name
