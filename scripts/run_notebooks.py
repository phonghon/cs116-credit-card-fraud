"""Chạy notebook tuần tự bằng đúng interpreter, dùng jupyter_client đã có."""
import logging
import os
import queue
import subprocess
import sys
from pathlib import Path
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import ROOT, load_config, save_json, setup_logging
import nbformat
from jupyter_client import KernelManager


def execute_notebook(path, timeout=300):
    notebook = nbformat.read(path, as_version=4)
    manager = KernelManager(kernel_name="python3")
    manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
    env = os.environ.copy()
    env.update(PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2", MKL_NUM_THREADS="2")
    started = monotonic()
    executed = 0
    logfile = ROOT / "results/logs" / f"{path.stem}_kernel.log"
    with logfile.open("w", encoding="utf-8") as log:
        try:
            options = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
            manager.start_kernel(cwd=str(ROOT), env=env, stdout=log, stderr=log, **options)
            client = manager.client()
            client.start_channels()
            client.wait_for_ready(timeout=60)
            for i, cell in enumerate(notebook.cells):
                if cell.cell_type != "code":
                    continue
                cell.outputs = []
                msg_id = client.execute(cell.source, stop_on_error=True)
                deadline = monotonic() + timeout
                while True:
                    if monotonic() > deadline:
                        raise TimeoutError(f"Cell {i} quá {timeout}s")
                    try:
                        msg = client.get_iopub_msg(timeout=1)
                    except queue.Empty:
                        continue
                    if msg.get("parent_header", {}).get("msg_id") != msg_id:
                        continue
                    kind = msg["msg_type"]
                    if kind == "execute_input":
                        cell.execution_count = msg["content"]["execution_count"]
                    elif kind in ("stream", "display_data", "execute_result", "error"):
                        cell.outputs.append(nbformat.v4.output_from_msg(msg))
                    elif kind == "clear_output":
                        cell.outputs = []
                    elif kind == "status" and msg["content"]["execution_state"] == "idle":
                        break
                executed += 1
                nbformat.write(notebook, path)
                errors = [o for o in cell.outputs if o.output_type == "error"]
                if errors:
                    raise RuntimeError(f"{path.name}, cell {i}: {errors[0]['ename']}: {errors[0]['evalue']}")
                logging.info("%s: cell %d hoàn tất", path.name, i)
            nbformat.validate(notebook)
            return {"notebook": str(path.relative_to(ROOT)), "status": "passed", "code_cells_executed": executed,
                    "seconds": monotonic() - started, "python_executable": sys.executable}
        finally:
            if 'client' in locals():
                client.stop_channels()
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)


if __name__ == "__main__":
    load_config()
    setup_logging("notebooks")
    report = []
    for name in ("00_data_audit.ipynb", "01_baseline.ipynb"):
        report.append(execute_notebook(ROOT / "notebooks" / name))
        save_json(ROOT / "results/evaluations/notebook_execution.json", report)
