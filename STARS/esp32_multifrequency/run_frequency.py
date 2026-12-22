"""Windows ESP-IDF 5.5 benchmark wrapper; retains all frozen V8 source/trace data.
Builds a separate ESP32 project per CPU frequency, checks config and board INFO,
flashes, smoke tests, then replays STARS and validation-calibrated Always NN.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys
from pathlib import Path
from run_board import HERE, check, hash_, save_json, TRANSPORT, ROW_BATCH_SIZE
FREQS=(80,160,240)
FILES=("CMakeLists.txt","main/CMakeLists.txt","main/main.cpp","main/core.h","main/model.h","main/protocol.h")

def config_defaults(mhz):
    check(mhz in FREQS,"Unsupported frequency")
    base=(HERE/"idf/sdkconfig.defaults").read_text()
    lines=[line for line in base.splitlines() if "CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ" not in line]
    return f"CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ_{mhz}=y\nCONFIG_ESP_DEFAULT_CPU_FREQ_MHZ={mhz}\n"+"\n".join(lines)+"\n"

def read_config(path):
    vals={}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("CONFIG_") and "=" in line:
            k,v=line.split("=",1); vals[k]=v
        elif line.startswith("# CONFIG_") and line.endswith(" is not set"):
            vals[line[2:-len(" is not set")]]="n"
    return vals

def verify_config(path,mhz):
    vals=read_config(path)
    check(vals.get("CONFIG_IDF_TARGET")=='"esp32"',"Not an ESP32 target")
    check(vals.get("CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ")==str(mhz),"Wrong generated CPU configuration; delete only the generated frequency build directory and retry")
    check(vals.get(f"CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ_{mhz}")=="y","Wrong CPU choice")
    for f in (40,80,160,240):
        if f!=mhz: check(vals.get(f"CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ_{f}","n")!="y","Multiple clock choices")
    check(vals.get("CONFIG_PM_ENABLE","n")=="n","Dynamic frequency scaling must be disabled")
    check(vals.get("CONFIG_ESPTOOLPY_FLASHSIZE")=='"4MB"',"Unexpected flash size")
    # Keep all other generated Kconfig values for comparison, excluding aliases of CPU clock choices.
    normalized={k:v for k,v in vals.items() if "DEFAULT_CPU_FREQ" not in k}
    digest=hashlib.sha256(json.dumps(normalized,sort_keys=True).encode("utf-8")).hexdigest()
    return vals,digest

def expected_hashes():
    hm=json.loads((HERE/"firmware_manifest.json").read_text())
    for rel,digest in hm["files"].items():
        check(hash_(HERE/"idf"/rel)==digest,f"Frozen firmware changed: {rel}")
    return hm["files"]

def prepare_project(build_root,mhz):
    hashes=expected_hashes()
    project=build_root/f"f{mhz}"
    if not project.exists():
        project.mkdir(parents=True)
        for rel in FILES:
            dest=project/rel
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(HERE/"idf"/rel,dest)
        (project/"sdkconfig.defaults").write_text(config_defaults(mhz),encoding="utf-8")
    for rel,digest in hashes.items():
        if rel=="sdkconfig.defaults":continue
        check(hash_(project/rel)==digest,f"Generated project's firmware changed: {rel}")
    check((project/"sdkconfig.defaults").read_text()==config_defaults(mhz),"Generated defaults changed; delete only the generated frequency directory and retry")
    return project,hashes

def execute(cmd,cwd,log,append=False,live=True):
    print("\n> "+" ".join(str(v) for v in cmd),flush=True)
    mode="a" if append else "w"
    with log.open(mode,encoding="utf-8") as f:
        f.write("\n> "+" ".join(str(v) for v in cmd)+"\n"); f.flush()
        with subprocess.Popen([str(v) for v in cmd],cwd=cwd,stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,text=True,encoding="utf-8",errors="replace") as proc:
            for line in proc.stdout:
                f.write(line);f.flush()
                if live:print(line,end="",flush=True)
            rc=proc.wait()
    check(rc==0,f"Command failed (exit {rc}); see {log}")

def one(mhz,split,output,build_root,port,idf,version):
    result=output/f"{split}_{mhz}MHz"
    if result.exists():
        status=result/"session.json"
        if status.exists() and json.loads(status.read_text()).get("status")=="PASS":
            saved=json.loads(status.read_text())
            check(saved.get("transport")==TRANSPORT and saved.get("row_batch_size")==ROW_BATCH_SIZE and saved.get("runner_sha256")==hash_(HERE/"run_board.py"),
                  f"Existing session uses another transport or runner: {result}. Use a fresh --output directory; do not mix benchmark versions.")
            print(f"SKIP completed {result}",flush=True);return
        raise RuntimeError(f"Output already exists but is incomplete: {result}. Rename this failed folder before retrying; completed results are not overwritten.")
    result.mkdir(parents=True)
    state={"status":"IN_PROGRESS","split":split,"cpu_mhz":mhz,"modes":[0,5],"repeat":3,"transport":TRANSPORT,"row_batch_size":ROW_BATCH_SIZE,"runner_sha256":hash_(HERE/"run_board.py")}
    save_json(result/"session.json",state)
    try:
        project,hashes=prepare_project(build_root,mhz)
        log=result/"build_flash.log"
        base=[sys.executable,str(idf)]
        if not (project/"sdkconfig").exists():
            execute(base+["set-target","esp32"],project,log)
        execute(base+["build"],project,log,append=True)
        cfg=project/"sdkconfig"
        vals,norm=verify_config(cfg,mhz)
        shutil.copyfile(cfg,result/"sdkconfig")
        app=project/"build"/"p_urgsync_v8.bin"
        check(app.is_file(),"Firmware binary missing")
        meta={"target":"esp32","cpu_config_mhz":mhz,"pm_enabled":False,
            "idf_cli_version":version,"sdkconfig_sha256":hash_(cfg),
            "non_frequency_config_sha256":norm,"firmware_files_sha256":hashes,
            "app_binary_sha256":hash_(app),"app_binary_bytes":app.stat().st_size}
        save_json(result/"build_manifest.json",meta)
        execute(base+["-p",port,"flash"],project,log,append=True)
        # Smoke prints JSON after serial verification; keep it separately.
        smoke_cmd=[sys.executable,str(HERE/"run_board.py"),"--port",port,"--cpu-mhz",str(mhz),"--smoke"]
        smoke=subprocess.run(smoke_cmd,cwd=HERE,check=True,capture_output=True,text=True)
        (result/"smoke.json").write_text(smoke.stdout,encoding="utf-8")
        sm=json.loads(smoke.stdout)
        check(sm["status"]=="PASS" and sm["info"]["cpu_mhz"]==mhz,"Smoke failed")
        check(sm["info"]["idf_version"] in version,"IDF CLI / board version mismatch")
        print(smoke.stdout,flush=True)
        replay=[sys.executable,str(HERE/"run_board.py"),"--port",port,"--cpu-mhz",str(mhz),
                "--split",split,"--mode","0,5","--repeat","3","--output",str(result/"replay")]
        execute(replay,HERE,result/"replay.log")
        bs=json.loads((result/"replay/board_summary.json").read_text())
        check(bs["status"]=="PASS" and bs["board"]["cpu_mhz"]==mhz and len(bs["runs"])==6 and all(r.get("transport")==TRANSPORT and r.get("row_batch_size")==ROW_BATCH_SIZE for r in bs["runs"]),
              "Incomplete replay")
        check(bs["board"]["idf_version"]==sm["info"]["idf_version"],"Unexpected board IDF version")
        state["status"]="PASS";save_json(result/"session.json",state)
    except BaseException as e:
        state.update(status="FAIL",error=str(e))
        if isinstance(e,subprocess.CalledProcessError) and e.stderr:state["stderr"]=e.stderr
        save_json(result/"session.json",state)
        raise

def main():
    if hasattr(sys.stdout,"reconfigure"):sys.stdout.reconfigure(errors="replace")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port",default="COM3")
    p.add_argument("--mhz",choices=["80","160","240","all"],default="all")
    p.add_argument("--split",choices=["test","external"],default="test",help="test=Oman; external=GAIN")
    p.add_argument("--output",type=Path,default=HERE/"results_multifrequency_v2")
    p.add_argument("--build-root",type=Path,default=HERE/"frequency_builds")
    a=p.parse_args()
    env=os.environ.get("IDF_PATH")
    check(env is not None,"Open ESP-IDF 5.5 PowerShell first (IDF_PATH missing)")
    idf=Path(env)/"tools/idf.py";check(idf.is_file(),"ESP-IDF idf.py not found")
    version=subprocess.check_output([sys.executable,str(idf),"--version"],text=True).strip()
    check(re.search(r"v5\.5(?:\.|\b)",version) is not None,f"Expected ESP-IDF 5.5.x, got {version}")
    import serial  # fail before any flash if missing
    output=a.output.resolve();root=a.build_root.resolve()
    check(output!=root,"Build and results directories must be different")
    output.mkdir(parents=True,exist_ok=True);root.mkdir(parents=True,exist_ok=True)
    print(f"ESP-IDF: {version}; split={a.split}; output={output}",flush=True)
    frequencies=FREQS if a.mhz=="all" else (int(a.mhz),)
    for mhz in frequencies:one(mhz,a.split,output,root,a.port,idf,version)
    print("Requested frequency sessions completed.",flush=True)
if __name__=="__main__":main()
