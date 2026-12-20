"""Desktop verification of exact portable firmware and serial protocol. No board timing claims."""
import argparse,json,subprocess,tempfile,os
from pathlib import Path
from run_board import load,row_command,compare_row,compare_end,info_parse,check,save_json,HERE
def main():
    p=argparse.ArgumentParser();p.add_argument("--evidence",type=Path,default=HERE/"evidence");p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/"host"
        subprocess.run([os.environ.get("CXX","g++"),"-std=c++17","-Wall","-Wextra","-Werror","-O2","-ffp-contract=off","-fno-fast-math",str(HERE/"host.cpp"),"-o",str(exe)],check=True)
        result={"status":"PASS","platform":"desktop only","cases":[]}
        for split in ("validation","test","external"):
            for mode in range(6):
                m,x,y,info=load(a.evidence,split,mode)
                inp="INFO\n"+f"START {mode}\n"+"".join(row_command(i,r) for i,r in enumerate(x))+"END\nBENCH\n"
                lines=subprocess.run([str(exe)],input=inp,text=True,capture_output=True,check=True).stdout.splitlines()
                check(len(lines)==len(x)+4,"Unexpected line count")
                bi=info_parse(lines[0],m,require_board=False);check(lines[1]==f"START {mode}","Start mismatch")
                max_gap=0.;mismatches=0
                for i,ref in enumerate(y):
                    d,bad,gap=compare_row(lines[i+2],i,ref);mismatches+=int(bad);max_gap=max(max_gap,gap)
                counts=compare_end(lines[-2],info["metrics"])
                check(not mismatches and max_gap<=1e-6,f"Mismatch {split} mode {mode}: {mismatches}, {max_gap}")
                b=lines[-1].split();check(b[:2]==["BENCH","128"] and abs(float(b[3])-88.8448029)<.001,"Kernel mismatch")
                case=dict(split=split,mode=mode,**{k:counts[k] for k in info["metrics"]},row_mismatches=mismatches,max_score_gap=max_gap)
                result["cases"].append(case);print(split,mode,len(x),"PASS",max_gap,flush=True)
        result["rows_checked"]=sum(c["rows"] for c in result["cases"]);result["comparisons"]=len(result["cases"])
        save_json(a.output,result)
if __name__=="__main__":main()
