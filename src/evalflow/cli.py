"""Local CLI. All paths are relative to the repository root."""
import os
from pathlib import Path

import typer
import yaml

from .core import ROOT,CACHE,prepare as freeze,load,save
from .engine import collect,execute

app=typer.Typer(no_args_is_help=True,invoke_without_command=True)


@app.callback()
def offline(version:bool=typer.Option(False,"--version")):
    if version:
        from importlib.metadata import version as release
        print(release("evalflow"))
        raise typer.Exit()
    os.environ.update(HF_HOME=str(CACHE.resolve()/"hf"),HF_HUB_OFFLINE="1",
                      HF_DATASETS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")


@app.command()
def doctor():
    import subprocess
    import sys
    subprocess.run([sys.executable,"scripts/check_env.py"],check=True)


@app.command()
def prepare(config:Path=typer.Option(...)):
    print(freeze(yaml.safe_load(config.read_bytes())))


@app.command()
def run(config:Path=typer.Option(...)):
    rid=freeze(yaml.safe_load(config.read_bytes()))
    print(rid,flush=True)
    print(execute(rid))


@app.command()
def resume(run_id:str=typer.Option(...)):
    print(execute(run_id))


@app.command()
def validate(run_id:str=typer.Option(...)):
    rows=collect(run_id)
    print(len(rows),sum(r["correct"] for r in rows))


@app.command()
def status(run_id:str=typer.Option(...)):
    from .core import read_plan
    read_plan(run_id)
    print(load(ROOT/run_id/"status.json"))


@app.command()
def compare(experiment:Path=typer.Option(...)):
    from .analysis import compare as pair
    data=load(experiment)
    for left,right in data["pairs"]:
        result=pair(left,right)
        save(Path("artifacts/comparisons")/(left+"-"+right+".json"),result)
        print({k:v for k,v in result.items() if k!="groups"})


@app.command()
def audit(experiment:Path=typer.Option(...)):
    from .audit import audit_experiment
    audit_experiment(experiment)


@app.command()
def report(experiment:Path=typer.Option(...),mode:str="local"):
    if mode not in ("public","local"):
        raise typer.BadParameter("Use public or local")
    from .reporting import build
    build(experiment,public=mode=="public")

@app.command()
def worker(once:bool=False):
    from .jobs import work
    work(once)


@app.command()
def rebuild():
    from .jobs import rebuild as restore
    restore()


@app.command()
def serve(port:int=8787):
    import sys,subprocess,uvicorn
    from filelock import FileLock,Timeout
    from .server import app as server
    Path("artifacts/v2").mkdir(parents=True,exist_ok=True)
    try:
        with FileLock("artifacts/worker.lock",timeout=0):
            pass
    except Timeout:
        pass
    else:
        with open("artifacts/v2/worker.log","ab") as log:
            subprocess.Popen([sys.executable,"-c","from evalflow.jobs import work;work()"],
                stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=os.name!="nt",
                creationflags=0x208 if os.name=="nt" else 0)
    uvicorn.run(server,host="127.0.0.1",port=port,proxy_headers=False)
