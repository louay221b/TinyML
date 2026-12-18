"""Frozen chronological v2 evaluation. Training/validation only for selection."""
from __future__ import annotations
import os
# Reproducible, avoid thread oversubscription for small MLPs.
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

import argparse
import hashlib
import json
import math
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

SEED = 42
EVENT_RECALL_TARGET = .90
ROUTE_CAP = .30
CLIP = 6.
FEATURES = ["temperature_last", "temperature_mean", "temperature_std", "temperature_delta_per_min",
            "ph_last", "ph_mean", "ph_std", "ph_delta_per_min"]
BOUNDS = ((25.5, 30.5), (6.5, 8.2))
HORIZON_MIN = 5.


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def group_max_scores(scores, y, ids):
    # One score per observed first-event ID: max among its positive windows.
    pos = np.flatnonzero(y == 1)
    if not len(pos):
        raise ValueError("No positive examples")
    keys, inverse = np.unique(ids[pos], return_inverse=True)
    best = np.full(len(keys), -np.inf)
    np.maximum.at(best, inverse, scores[pos])
    return keys, best


def operating_threshold(scores, y, ids, recall_target=EVENT_RECALL_TARGET):
    """Largest validation threshold achieving target event recall."""
    _, best = group_max_scores(scores, y, ids)
    needed = math.ceil(recall_target * len(best))
    return float(np.sort(best)[::-1][needed-1])


def metrics(scores, decision, y, ids, lead):
    decision = np.asarray(decision,dtype=bool)
    p, n = y == 1, y == 0
    tp, fp, tn, fn = (int(np.sum(z)) for z in (decision&p,decision&n,~decision&n,~decision&p))
    precision = tp/(tp+fp) if tp+fp else 0.
    recall = tp/(tp+fn) if tp+fn else None
    fpr = fp/(fp+tn) if fp+tn else None
    f1 = 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
    events = np.unique(ids[p])
    hits = np.unique(ids[p&decision])
    # Earliest correct prediction per event in eligible windows, measured by maximum lead.
    by_event = {}
    for event, seconds in zip(ids[p&decision], lead[p&decision]):
        by_event[event] = max(by_event.get(event, 0.), float(seconds))
    return {"rows":len(y),"tp":tp,"fp":fp,"tn":tn,"fn":fn,
            "precision":precision,"window_recall":recall,"window_fpr":fpr,"f1":f1,
            "accuracy":(tp+tn)/len(y),
            "average_precision":float(average_precision_score(y,scores)) if p.any() and n.any() else None,
            "roc_auc":float(roc_auc_score(y,scores)) if p.any() and n.any() else None,
            "event_count":len(events),"events_detected":len(hits),
            "event_recall":len(hits)/len(events) if len(events) else None,
            "median_earliest_correct_lead_s":float(np.median(list(by_event.values()))) if by_event else None}


def rule_scores(x):
    # Linear extrapolation, normalized by each sensor's operating-range width.
    # Equal treatment by OR (max), not an arbitrary weighted score.
    scores=[]
    for i,(lo,hi) in zip((0,4),BOUNDS):
        projected=x[:,i]+HORIZON_MIN*x[:,i+3]
        scores.append(np.maximum((lo-projected)/(hi-lo),(projected-hi)/(hi-lo)))
    return np.max(np.column_stack(scores), axis=1)


def clipped(scaler,x):
    return np.clip(scaler.transform(x),-CLIP,CLIP)


def quantize_mlp(model, x_train):
    """Reference symmetric int8 weights and activations, int32 bias/MAC.

    Float requantization and sigmoid are used in this reference; not TFLite,
    not an integer-only runtime, and not a hardware benchmark.
    Calibration uses training inputs only.
    """
    scale=CLIP/127.
    layers=[]
    a=x_train.copy()
    for index,(w,b) in enumerate(zip(model.coefs_, model.intercepts_)):
        ws=max(float(np.max(np.abs(w)))/127.,1e-12)
        qw=np.rint(w/ws).clip(-127,127).astype(np.int8)
        qb64=np.rint(b/(scale*ws)).astype(np.int64)
        worst=127*np.abs(qw.astype(np.int64)).sum(axis=0)+np.abs(qb64)
        if np.max(worst)>=np.iinfo(np.int32).max:
            raise ValueError("int32 accumulation could overflow")
        last=index==len(model.coefs_)-1
        z=a@w+b
        if not last:
            a=np.maximum(z,0.)
            outscale=max(float(np.quantile(a,.999))/127.,1e-12)
        else:
            outscale=None
        layers.append({"weights_int8":qw.tolist(),"bias_int32":qb64.astype(np.int32).tolist(),
                       "input_scale":scale,"weight_scale":ws,"output_scale":outscale})
        scale=outscale
    return layers


def q_predict(x,layers):
    q=np.rint(x/layers[0]["input_scale"]).clip(-127,127).astype(np.int8)
    for layer in layers:
        w=np.asarray(layer["weights_int8"],dtype=np.int32)
        b=np.asarray(layer["bias_int32"],dtype=np.int32)
        acc=q.astype(np.int32)@w+b
        z=acc.astype(np.float64)*layer["input_scale"]*layer["weight_scale"]
        if layer["output_scale"] is None:
            return expit(z.ravel())
        q=np.rint(np.maximum(z,0.)/layer["output_scale"]).clip(0,127).astype(np.int8)
    raise AssertionError("Missing output layer")


def selection_key(m, complexity):
    return (m["window_fpr"],-m["event_recall"],-m["average_precision"],complexity)


def evaluate_at(scores,threshold,split):
    y,ids,lead=split["y"],split["events"],split["lead"]
    return metrics(scores,scores>=threshold,y,ids,lead)


def tune_scores(scores, split):
    threshold=operating_threshold(scores,split["y"],split["events"])
    return threshold,evaluate_at(scores,threshold,split)


def make_candidates():
    for cw in (None,"balanced"):
        for c in (.1,1.,10.):
            yield "LR", {"C":c,"class_weight":cw}, LogisticRegression(C=c,class_weight=cw,max_iter=500,random_state=SEED)
        for depth in (3,4,6,8):
            for leaf in (20,60):
                yield "DT", {"max_depth":depth,"min_samples_leaf":leaf,"class_weight":cw}, DecisionTreeClassifier(max_depth=depth,min_samples_leaf=leaf,class_weight=cw,random_state=SEED)
        for depth in (4,6,8):
            for trees in (16,32):
                yield "RF", {"max_depth":depth,"n_estimators":trees,"min_samples_leaf":20,"class_weight":cw}, RandomForestClassifier(max_depth=depth,n_estimators=trees,min_samples_leaf=20,class_weight=cw,n_jobs=2,random_state=SEED)
        for hidden in ((8,),(16,),(16,8)):
            for alpha in (.001,.01):
                yield "NN", {"hidden_layer_sizes":list(hidden),"alpha":alpha,"class_weight":cw,"max_iter":160}, MLPClassifier(hidden_layer_sizes=hidden,alpha=alpha,max_iter=160,batch_size=256,learning_rate_init=.003,random_state=SEED,early_stopping=False)


def model_size(kind, model):
    if kind=="DT": return int(model.tree_.node_count)
    if kind=="RF": return int(sum(e.tree_.node_count for e in model.estimators_))
    if kind=="LR": return int(model.coef_.size+model.intercept_.size)
    return int(sum(w.size+b.size for w,b in zip(model.coefs_,model.intercepts_)))


def route(dt,threshold,gate):
    if gate is None: return np.zeros(len(dt), dtype=bool)
    lo,hi=gate
    return (dt>=threshold-lo)&(dt<=threshold+hi)


def cascade_scores(dt,nn,td,tn,gate):
    r=route(dt,td,gate)
    return np.where(r,nn-tn,dt-td),r


def per_group(scores,decision,split, group):
    results={}
    for item in sorted(np.unique(group)):
        at=group==item
        results[str(item)]=metrics(scores[at],decision[at],split["y"][at],split["events"][at],split["lead"][at])
    return results


def main(args):
    expected=json.loads(args.manifest.read_text(encoding="utf-8"))
    if sha(args.dataset)!=expected["output_sha256"]:
        raise ValueError("Dataset hash does not match frozen v2 manifest")
    if expected["feature_columns"]!=FEATURES or expected["config"]["horizon_s"]!=300:
        raise ValueError("Unexpected input schema/configuration")
    for s,(lo,hi) in zip(("temperature","ph"),BOUNDS):
        if expected["config"]["bounds"][s]!=[lo,hi]:
            raise ValueError("Unexpected operating range")
    df=pd.read_csv(args.dataset)
    splits={}
    for name in ("train","validation","test"):
        f=df[df.split.eq(name)].copy()
        x=f[FEATURES].to_numpy(dtype=float)
        y=f.label.to_numpy(dtype=int)
        if not np.isfinite(x).all() or set(y)!={0,1} or len(y)!=expected["partitions"][name]["rows"]:
            raise ValueError("Unexpected split contents")
        if int(y.sum())!=expected["partitions"][name]["positive"]:
            raise ValueError("Class count mismatch")
        splits[name]={"x":x,"y":y,"events":f.future_event_id.fillna("").to_numpy(dtype=str),
                      "lead":f.lead_time_s.to_numpy(dtype=float),
                      "pond":f.pond.to_numpy(dtype=str),"frame":f}
    tr,va=splits["train"],splits["validation"]
    scaler=StandardScaler().fit(tr["x"])
    xtr,xva=clipped(scaler,tr["x"]),clipped(scaler,va["x"])
    balanced=compute_sample_weight("balanced",tr["y"])
    sweep=[]
    selected={}
    for kind,cfg,model in make_candidates():
        scale=kind in ("LR","NN")
        train_x=xtr if scale else tr["x"]
        valid_x=xva if scale else va["x"]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always",ConvergenceWarning)
            if kind=="NN":
                model.fit(train_x,tr["y"],sample_weight=balanced if cfg["class_weight"] else None)
            else:
                model.fit(train_x,tr["y"])
        val_scores=model.predict_proba(valid_x)[:,1]
        th,m=tune_scores(val_scores,va)
        complexity=model_size(kind,model)
        info={"model":kind,"config":cfg,"threshold":th,"validation":m,"size_proxy":complexity,
              "convergence_warning":any(issubclass(w.category,ConvergenceWarning) for w in caught)}
        sweep.append(info)
        key=selection_key(m,complexity)
        if kind not in selected or key<selected[kind]["key"]:
            selected[kind]={"key":key,"model":model,"info":info}
        print(kind,cfg,"val event",round(m["event_recall"],3),"FPR",round(m["window_fpr"],4),flush=True)
    # Quantized NN is derived from the selected float NN; calibration is train only.
    layers=quantize_mlp(selected["NN"]["model"],xtr)
    qva=q_predict(xva,layers)
    qt,qm=tune_scores(qva,va)
    rule_val=rule_scores(va["x"])
    rule_t,rule_m=tune_scores(rule_val,va)
    dtva=selected["DT"]["model"].predict_proba(va["x"])[:,1]
    dtth=selected["DT"]["info"]["threshold"]
    # A bounded cascade is a candidate only; routing fractions are not energy.
    widths=(0., .025, .05, .10, .20, .30, .50)
    gates=[None]+[(lo,hi) for lo in widths for hi in widths]
    gate_search=[]
    for gate in gates:
        scores,r=cascade_scores(dtva,qva,dtth,qt,gate)
        m=metrics(scores,scores>=0.,va["y"],va["events"],va["lead"])
        rate=float(np.mean(r))
        feasible=rate<=ROUTE_CAP and m["event_recall"]>=EVENT_RECALL_TARGET
        gate_search.append({"gate":gate,"validation":m,"nn_route_fraction":rate,
                            "feasible":bool(feasible)})
    feasible=[g for g in gate_search if g["feasible"]]
    if not feasible:
        raise ValueError("No valid cascade; standalone DT should meet validation target")
    choice=min(feasible,key=lambda g:(g["validation"]["window_fpr"],g["nn_route_fraction"],
                                      -g["validation"]["event_recall"]))
    # All model configurations, thresholds and gating decisions now locked.
    args.output_dir.mkdir(parents=True,exist_ok=True)
    freeze={"protocol":"v2 chronological; maximize threshold meeting >=90% validation event recall, select lowest validation FPR",
            "seed":SEED,"dataset_sha256":expected["output_sha256"],
            "event_recall_target":EVENT_RECALL_TARGET,"validation_nn_route_cap":ROUTE_CAP,
            "selected":{k:v["info"] for k,v in selected.items()},
            "rule_threshold":rule_t,"quantized_nn_threshold":qt,"cascade_gate":choice,
            "test_not_used_in_selection":True,"features":FEATURES}
    (args.output_dir/"selection_manifest.json").write_text(json.dumps(freeze,indent=2,allow_nan=False)+"\n")
    # Store trained parameters for reproducibility; do not load untrusted joblib files.
    joblib.dump({"scaler":scaler,"models":{k:v["model"] for k,v in selected.items()}},
                args.output_dir/"trained_models.joblib",compress=3)
    (args.output_dir/"nn_int8_reference.json").write_text(json.dumps({
        "features":FEATURES,"scaler_mean":scaler.mean_.tolist(),"scaler_scale":scaler.scale_.tolist(),
        "clip":CLIP,"layers":layers,"threshold":qt,
        "implementation":"int8 weights/activations, int32 MAC, floating scaling/sigmoid; not TFLite"},indent=2)+"\n")
    # Only now use held-out test features/labels to measure final frozen candidates.
    results={}
    predictions={}
    for name,sp in splits.items():
        x=sp["x"]; xs=clipped(scaler,x)
        scores={"Linear rule (fixed)":rule_scores(x),"Linear rule (tuned)":rule_scores(x)}
        thresholds={"Linear rule (fixed)":0.,"Linear rule (tuned)":rule_t}
        for key,v in selected.items():
            scores[key]=v["model"].predict_proba(xs if key in ("LR","NN") else x)[:,1]
            thresholds[key]=v["info"]["threshold"]
        scores["NN_INT8_ref"]=q_predict(xs,layers);thresholds["NN_INT8_ref"]=qt
        scores["Cascade"],rr=cascade_scores(scores["DT"],scores["NN_INT8_ref"],dtth,qt,choice["gate"])
        thresholds["Cascade"]=0.
        pred=sp["frame"][["pond","timestamp_utc","label","future_event_id"]].copy()
        results[name]={}
        for key,sc in scores.items():
            dec=sc>=thresholds[key]
            m=metrics(sc,dec,sp["y"],sp["events"],sp["lead"])
            m["threshold"]=thresholds[key]
            if key=="Cascade": m["nn_route_fraction"]=float(rr.mean())
            if name=="test":
                m["per_pond"]=per_group(sc,dec,sp,sp["pond"])
                pos=sp["y"]==1
                by_sensor={}
                sensors=np.array([s.rsplit(":",1)[-1] for s in sp["events"]])
                for sensor in sorted(set(sensors[pos])):
                    mask=pos&(sensors==sensor)
                    by_sensor[sensor]={"events":len(np.unique(sp["events"][mask])),
                                       "detected":len(np.unique(sp["events"][mask&dec]))}
                m["positive_events_by_first_sensor"]=by_sensor
            results[name][key]=m
            pred[key+"_score"]=sc;pred[key+"_alert"]=dec.astype(int)
        pred["cascade_routed_to_nn"]=rr.astype(int)
        predictions[name]=pred
    report={**freeze,"versions":{"numpy":np.__version__,"pandas":pd.__version__,"sklearn":sklearn.__version__},
            "sweep":sweep,"cascade_sweep":gate_search,"results":results,
            "limitations":["Single chronological split and one random seed; correlated windows.",
                           "Event recall is among first-event IDs represented in positive windows, not all raw events.",
                           "No pH event in validation; predominantly temperature excursions and pond 7.",
                           "Class weights do not calibrate probabilities; thresholds use validation scores.",
                           "Quantized reference uses integer MAC and floating rescaling; hardware RAM, latency, energy not measured.",
                           "Cascade score is a threshold margin, not calibrated probability; routing cap is a design proxy.",
                           "No full synchronization replay or unseen-pond validation yet."]}
    (args.output_dir/"comparison_report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    predictions["test"].to_csv(args.output_dir/"test_predictions.csv",index=False)
    for key,m in results["test"].items():
        print(key,"event recall",round(m["event_recall"],4),"FPR",round(m["window_fpr"],4),"AP",round(m["average_precision"],4),"F1",round(m["f1"],4),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,required=True)
    main(p.parse_args())
