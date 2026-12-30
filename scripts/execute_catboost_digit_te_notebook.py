"""Execute notebook tiếp nối bằng đúng Python hiện tại; không fit/install."""
import sys
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import time
import subprocess
import nbformat
from jupyter_client import KernelManager
from src.common import ROOT,load_config,save_json
from src.catboost_digit_te import OUT


def main():
    load_config()
    path=ROOT/'notebooks/12_catboost_digit_te_recovery.ipynb'
    nb=nbformat.read(path,as_version=4)
    manager=KernelManager(kernel_name='python3')
    manager.kernel_spec.argv=[sys.executable,'-B','-X','utf8','-m','ipykernel_launcher','-f','{connection_file}']
    started=time.perf_counter();executed=0;errors=[];client=None
    with (OUT/'notebook_kernel.log').open('w',encoding='utf-8') as log:
        try:
            manager.start_kernel(cwd=str(ROOT),stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
            client=manager.blocking_client();client.start_channels();client.wait_for_ready(timeout=60)
            for cell in nb.cells:
                if cell.cell_type!='code':continue
                cell.outputs=[]
                def capture(message):
                    kind=message['header']['msg_type']
                    if kind in ['stream','display_data','execute_result','error']:
                        cell.outputs.append(nbformat.v4.output_from_msg(message))
                    elif kind=='clear_output':cell.outputs=[]
                reply=client.execute_interactive(cell.source,timeout=120,output_hook=capture)
                cell.execution_count=reply['content']['execution_count'];executed+=1
                if reply['content']['status']!='ok':errors.append(reply['content']);break
        finally:
            if manager.has_kernel:manager.shutdown_kernel(now=True)
            if client is not None:client.stop_channels()
    nbformat.validate(nb);nbformat.write(nb,path)
    result=dict(passed=not errors and executed==sum(c.cell_type=='code' for c in nb.cells),
        code_cells_executed=executed,error_outputs=len(errors),kernel_python=sys.executable,
        wall_seconds=time.perf_counter()-started,model_fits=0,executor='jupyter_client execute_interactive')
    save_json(OUT/'notebook_execution.json',result)
    save_json(OUT/'notebook_run.json',dict(result,errors=errors))
    print(result)
    if errors:raise RuntimeError('Notebook execution failed')


if __name__=='__main__':main()
