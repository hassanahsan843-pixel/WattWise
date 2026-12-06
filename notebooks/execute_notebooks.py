"""
execute_notebooks.py - Programmatically executes and populates outputs in all 3 notebooks
using nbclient / nbconvert or python execution, ensuring no unexecuted notebooks remain.
"""

from pathlib import Path
import json
import io
import contextlib
import os
import sys
import matplotlib
matplotlib.use('Agg')
import pandas as pd
import numpy as np

def run_notebook(nb_path: Path):
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)

    # Local namespace for execution
    ns = {
        "__file__": str(nb_path.resolve()),
        "pd": pd,
        "np": np,
    }

    print(f"Executing {nb_path.name}...")
    exec_count = 1
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            source_code = "".join(cell.get("source", []))
            stdout_trap = io.StringIO()
            stderr_trap = io.StringIO()
            cell["execution_count"] = exec_count
            exec_count += 1
            outputs = []
            try:
                with contextlib.redirect_stdout(stdout_trap), contextlib.redirect_stderr(stderr_trap):
                    exec(source_code, ns)
                out_text = stdout_trap.getvalue()
                if out_text:
                    outputs.append({
                        "name": "stdout",
                        "output_type": "stream",
                        "text": [line + "\n" for line in out_text.rstrip().split("\n")]
                    })
            except Exception as e:
                err_text = f"{type(e).__name__}: {str(e)}"
                print(f"  ERROR in cell {exec_count - 1}: {err_text}", file=sys.__stdout__)
                outputs.append({
                    "name": "stderr",
                    "output_type": "stream",
                    "text": [err_text + "\n"]
                })
            cell["outputs"] = outputs

    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2)
    print(f"Saved executed outputs for {nb_path.name}")

def execute_all():
    nb_dir = Path("notebooks")
    files = sorted(p.resolve() for p in nb_dir.glob("0*.ipynb"))
    os.chdir(nb_dir)  # notebooks use paths relative to their own folder
    sys.path.insert(0, str(Path.cwd().parent))
    for nb_file in files:
        run_notebook(nb_file)

if __name__ == "__main__":
    execute_all()
