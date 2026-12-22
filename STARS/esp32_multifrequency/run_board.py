"""V8 ESP32 serial benchmark; standard library + pyserial, no model fitting.
Expected values remain on PC; only sequence, reset, elapsed seconds and sensor values are transmitted.
"""
import argparse,csv,hashlib,json,math,statistics,time,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
TRANSPORT="stop-and-wait-v1"
ROW_BATCH_SIZE=1
UART_BAUD=460800
COUNT_KEYS=["rows","packets","pre_violations","nn_calls","opportunities","shadow_packets","optional_packets",
            "optional_cap_breaches","inference_cap_breaches","total_overrun_rows","max_overrun","history_max","free_heap","min_free_heap"]
ROW_KEYS=["seq","action","called","score","opportunity","violation","shadow","optional","decision_us"]
EXPECTED_KEYS=["action","called","score","opportunity","violation","shadow","optional"]
def check(c,msg):
    if not c:raise RuntimeError(msg)
def hash_(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read_csv(p):
    with p.open(newline="",encoding="utf-8") as f:return list(csv.DictReader(f))
def save_json(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")
def stats(v):
    if not v:return {"n":0,"median":None,"p95":None,"max":None,"sum":0,"mean":None}
    z=sorted(v);return {"n":len(z),"median":statistics.median(z),"p95":z[math.ceil(.95*len(z))-1],"max":z[-1],"sum":sum(z),"mean":statistics.mean(z)}
def load(evidence,split,mode):
    m=json.loads((evidence/"manifest.json").read_text())
    d=m["splits"][split];info=d["modes"][str(mode)]
    a=evidence/f"{split}_input.csv";b=evidence/f"{split}_mode{mode}.csv"
    check(hash_(a)==d["input_sha256"] and hash_(b)==info["sha256"],"Evidence hash mismatch")
    x,y=read_csv(a),read_csv(b);check(len(x)==len(y)==d["rows"],"Evidence row count mismatch")
    return m,x,y,info
def row_command(i,r):
    # Input decimal strings are unchanged from the locked corpus.
    return "ROW {} {} {} {} {} {}\n".format(i,r["reset"],r["elapsed_s"],r["temperature_c"],r["ph"],r["do_mg_l"])
def info_parse(line,manifest,require_board=True,expected_cpu_mhz=240):
    v=line.split();check(len(v)==10 and v[:2]==["INFO","V8"],f"Unexpected INFO: {line}")
    check(v[2]==manifest["model_sha256"] and v[3]==manifest["selection_sha256"],"Wrong model/selection; flash V8 firmware")
    if require_board:check(v[4]!="DESKTOP" and int(v[5])==expected_cpu_mhz,f"Expected physical ESP32 configured {expected_cpu_mhz} MHz; received {v[4]} {v[5]} MHz")
    return dict(model_sha256=v[2],selection_sha256=v[3],idf_version=v[4],cpu_mhz=int(v[5]),engine_bytes=int(v[6]),
                free_heap=int(v[7]),min_free_heap=int(v[8]),history_capacity=int(v[9]))
def compare_row(line,idx,ref):
    v=line.split();check(len(v)==10 and v[0]=="ROW",f"Unexpected row {idx}: {line}")
    d=dict(zip(ROW_KEYS,[int(v[1]),int(v[2]),int(v[3]),float(v[4]),*map(int,v[5:])]))
    check(d["seq"]==idx,f"UART sequence mismatch at {idx}")
    check(d["decision_us"]>=0 and math.isfinite(d["score"]),f"Invalid result at {idx}")
    mismatch=any(d[k]!=int(ref[k]) for k in EXPECTED_KEYS if k!="score")
    gap=abs(d["score"]-float(ref["score"]))
    return d,mismatch,gap
def compare_end(line,expected):
    v=line.split();check(len(v)==len(COUNT_KEYS)+1 and v[0]=="END",f"Unexpected END: {line}")
    d=dict(zip(COUNT_KEYS,map(int,v[1:])))
    check(all(d[k]==expected[k] for k in expected),f"Summary mismatch: {d} vs {expected}")
    return d
class Board:
    def __init__(self,port):
        import serial
        self.s=serial.Serial(port=None,baudrate=UART_BAUD,timeout=15,write_timeout=15)
        self.s.port=port;self.s.dtr=False;self.s.rts=False;self.s.open()
        time.sleep(2);self.s.reset_input_buffer()
    def send(self,s):
        payload=s.encode("ascii")
        written=self.s.write(payload)
        check(written==len(payload),f"UART short write: {written}/{len(payload)} bytes")
        self.s.flush()
    def read(self):
        b=self.s.readline()
        check(b.endswith(b"\n"),f"UART timeout/incomplete line: {b!r}. Close monitor, check COM port and firmware.")
        return b.decode("ascii").strip()
    def ask(self,s):self.send(s+"\n");return self.read()
    def close(self):self.s.close()
def bench(board,n):
    vals=[];checks=[]
    for _ in range(n):
        v=board.ask("BENCH").split()
        check(len(v)==4 and v[0]=="BENCH" and int(v[1])==128 and int(v[2])>0,"Invalid benchmark")
        val=float(v[3]);check(math.isfinite(val) and abs(val-88.8448029)<.001,"Kernel checksum mismatch")
        vals.append(int(v[2])/int(v[1]));checks.append(val)
    return {"synthetic_kernel_mean_us_per_batch":stats(vals),"batch_size":128,"checksum":checks,
            "batch_mean_samples_us":vals}
def smoke(board,m,cpu_mhz):
    info=info_parse(board.ask("INFO"),m,expected_cpu_mhz=cpu_mhz)
    for mode in range(6):
        check(board.ask(f"START {mode}")==f"START {mode}","START failed")
        for i,(reset,dt,x) in enumerate([(1,0,(28,7.5,8)),(0,60,(28,7.5,8.1)),(0,60,(29,7.5,8.1))]):
            ref=dict(action=[1,0,2][i],called=0,score=-1,opportunity=0,violation=int(i==2),shadow=[1,1,2][i],optional=0)
            d,bad,gap=compare_row(board.ask(f"ROW {i} {reset} {dt} {x[0]} {x[1]} {x[2]}"),i,ref)
            check(not bad and gap==0,"Smoke mismatch")
        compare_end(board.ask("END"),dict(rows=3,packets=2,pre_violations=1,nn_calls=0,opportunities=0,shadow_packets=2,optional_packets=0,optional_cap_breaches=0,inference_cap_breaches=0,total_overrun_rows=0,max_overrun=0,history_max=3))
    return {"status":"PASS","info":info,"modes_checked":6,"kernel":bench(board,3)}
def run(board,manifest,x,y,info,mode,split,run_index,output,cpu_mhz):
    before=info_parse(board.ask("INFO"),manifest,expected_cpu_mhz=cpu_mhz)
    name=manifest["modes"][str(mode)]
    check(board.ask(f"START {mode}")==f"START {mode}","START failed")
    errors=score_errors=0;max_gap=0.;with_nn=[];without_nn=[]
    start=time.monotonic()
    fpath=output/f"{split}_mode{mode}_run{run_index}.csv"
    with fpath.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=["timestamp_utc",*ROW_KEYS]);w.writeheader()
        # Stop-and-wait: never queue another observation until the board's
        # response to the previous observation has been received and verified.
        # A retransmission could advance the state twice; abort on errors.
        for i,row in enumerate(x):
            command=row_command(i,row)
            try:
                board.send(command)
                d,err,gap=compare_row(board.read(),i,y[i])
                check(not err and gap<=1e-6,f"Row parity mismatch: fields={err}, score gap={gap}")
            except Exception as e:
                raise RuntimeError(f"{split} mode {mode} run {run_index}, row {i}: {e}; command={command.strip()!r}; no automatic retry. Restart the complete replay.") from e
            errors+=int(err);score_errors+=int(gap>1e-6);max_gap=max(max_gap,gap)
            (with_nn if d["called"] else without_nn).append(d["decision_us"])
            w.writerow({"timestamp_utc":row["timestamp_utc"],**d})
            stop=i+1
            if stop%1024==0 or stop==len(x):
                print(f"{split} mode {mode} run {run_index}: {stop}/{len(x)}",flush=True)
    counts=compare_end(board.ask("END"),info["metrics"])
    after=info_parse(board.ask("INFO"),manifest,expected_cpu_mhz=cpu_mhz)
    check(before["idf_version"]==after["idf_version"] and before["engine_bytes"]==after["engine_bytes"],"Board identity changed during run")
    result={"split":split,"mode":mode,"method":name,"run":run_index,**counts,
        "model_sha256":manifest["model_sha256"],"selection_sha256":manifest["selection_sha256"],
        "evidence_sha256":info["sha256"],"cpu_mhz":cpu_mhz,"transport":TRANSPORT,"row_batch_size":ROW_BATCH_SIZE,"board_before":before,"board_after":after,"decision_us":stats(with_nn+without_nn),"with_inference_us":stats(with_nn),
        "without_inference_us":stats(without_nn),"row_mismatches":errors,"score_mismatches_gt_1e_6":score_errors,
        "max_score_gap":max_gap,"serial_wall_seconds":round(time.monotonic()-start,3)}
    save_json(output/f"{split}_mode{mode}_run{run_index}.json",result);print(json.dumps(result),flush=True)
    check(errors==0 and score_errors==0,"Board parity failed; do not interpret timing as a successful replay")
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument("--port",required=True);p.add_argument("--evidence",type=Path,default=HERE/"evidence")
    p.add_argument("--cpu-mhz",type=int,choices=[80,160,240],default=240,help="Required firmware CPU configuration");p.add_argument("--smoke",action="store_true");p.add_argument("--split",choices=["validation","test","external"],default="test")
    p.add_argument("--mode",default="0",help="0-5, comma-separated modes, or all");p.add_argument("--repeat",type=int,default=3)
    p.add_argument("--output",type=Path);a=p.parse_args()
    m=json.loads((a.evidence/"manifest.json").read_text())
    check(a.smoke or a.output is not None,"Supply --output for a replay")
    check(a.repeat>=1,"repeat must be positive")
    modes=list(range(6)) if a.mode=="all" else [int(i) for i in a.mode.split(",")]
    check(len(set(modes))==len(modes) and all(0<=i<6 for i in modes),"Invalid modes")
    if not a.smoke:
        a.output.mkdir(parents=True,exist_ok=False)
        save_json(a.output/"request.json",dict(split=a.split,modes=modes,repeat=a.repeat,port=a.port,baud=UART_BAUD,cpu_mhz=a.cpu_mhz,order="alternating by repeat",transport=TRANSPORT,row_batch_size=ROW_BATCH_SIZE,runner_sha256=hash_(Path(__file__))))
    b=Board(a.port)
    try:
        if a.smoke:print(json.dumps(smoke(b,m,a.cpu_mhz),indent=2));return
        board_info=info_parse(b.ask("INFO"),m,expected_cpu_mhz=a.cpu_mhz);save_json(a.output/"board_info.json",board_info)
        kernel=bench(b,32);save_json(a.output/"kernel_benchmark.json",kernel)
        rs=[]
        for r in range(1,a.repeat+1):
            # Interleave comparisons: alternating order limits systematic warm-up bias.
            for mode in (modes if r%2 else list(reversed(modes))):
                mm,x,y,info=load(a.evidence,a.split,mode)
                rs.append(run(b,mm,x,y,info,mode,a.split,r,a.output,a.cpu_mhz))
                save_json(a.output/"board_summary.json",{"status":"PASS" if len(rs)==len(modes)*a.repeat else "IN_PROGRESS","board":board_info,"kernel":kernel,"runs":rs})
    except BaseException as e:
        if a.output and not a.smoke:save_json(a.output/"failure.json",{"status":"FAIL","error":str(e)})
        raise
    finally:b.close()
if __name__=="__main__":main()
