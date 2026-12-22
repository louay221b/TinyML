"""Generate the four manuscript figures from frozen V8/V13 evidence."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, EngFormatter

BASE = Path(__file__).resolve().parents[1]
E = BASE / "evidence"
OUT = BASE / "figures"
BLUE = "#166287"
ORANGE = "#BA642C"
GRAY = "#69747F"
GREEN = "#237A63"
DARK = "#202631"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.0,
    "axes.labelsize": 8.0, "axes.titlesize": 8.5,
    "axes.titleweight": "bold", "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "text.color": DARK, "axes.labelcolor": DARK,
    "axes.edgecolor": "#808994", "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": .65,
    "grid.color": "#D8DDE2", "grid.linewidth": .5,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    "figure.facecolor": "white"
})

def save(fig,name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)

# 1. Predictive performance. Chance ROC-AUC = .5; the AP
# reference is the exact positive prevalence in each split.
d=json.loads((E/"classifier_metrics.json").read_text())["context_metrics"]
splits=["train","validation","test","external"]
labels=["Oman\ntrain","Oman\nval.","Oman\ntest","GAIN"]
x=np.arange(len(splits))
fig,ax=plt.subplots(1,2,figsize=(4.75,2.25))
for a,key,title,ylim in [(ax[0],"roc_auc","(a) ROC-AUC",(0,1)),(ax[1],"average_precision","(b) Average precision",(0,.55))]:
    a.set_axisbelow(True);a.grid(axis="y")
    for rep,shift,c in [("float",-.16,GRAY),("int8",.16,BLUE)]:
        y=[d[s][rep][key] for s in splits]
        a.bar(x+shift,y,.30,label="Float" if rep=="float" else "INT8",
              color=c,edgecolor="white",linewidth=.3,zorder=3)
    if key=="roc_auc":
        a.axhline(.5,color=ORANGE,ls="--",lw=.9,zorder=4)
    else:
        a.scatter(x,[d[s]["prevalence"] for s in splits],marker="_",s=90,
                  color=ORANGE,linewidth=1.6,zorder=4,clip_on=False)
    a.set_xticks(x,labels);a.set_ylim(*ylim);a.set_title(title)
    a.tick_params(axis="x",length=0)
ref=Line2D([],[],color=ORANGE,marker="_",linestyle="--",label="No-skill reference")
fig.legend([ax[0].patches[0],ax[0].patches[4],ref],
           ["Float","INT8","No-skill reference"],loc="lower center",
           bbox_to_anchor=(.5,.005),ncol=3,frameon=False,handlelength=1.5,columnspacing=1.0)
fig.subplots_adjust(left=.085,right=.99,bottom=.28,top=.88,wspace=.38)
save(fig,"prediction_metrics")

# 2. Exact software replay operating points. Overhead is relative
# to the reactive policy for that site; y = count of observed exceedances.
b=json.loads((E/"baseline_comparison.json").read_text())["splits"]
fig,ax=plt.subplots(1,2,figsize=(4.75,2.35))
styles={
    "reactive":("R/P","o",GRAY),
    "guarded_periodic":("GP","s",GRAY),
    "linear_do":("L","^",GREEN),
    "always_do":("AN","D",ORANGE),
    "risk_only":("RN","v",GRAY),
    "selective_25":("STARS","*",BLUE),
}
offsets={
    "test":{"reactive":(5,4),"guarded_periodic":(-12,-10),"linear_do":(5,4),
            "always_do":(-12,-10),"risk_only":(-14,6),"selective_25":(0,-13)},
    "external":{"reactive":(5,6),"guarded_periodic":(-10,6),"linear_do":(5,4),
                "selective_25":(4,-13)}
}
for a,split,name in zip(ax,["test","external"],["(a) Oman","(b) GAIN"]):
    pol=b[split]["policies"];R=pol["reactive"]["updates"]
    st=pol["selective_25"]["updates"]; tol=b[split]["traffic_match_tolerance_packets"]
    conv=lambda A:100*(A-R)/R
    a.axvspan(conv(st-tol),conv(st+tol),color=BLUE,alpha=.11,zorder=0)
    a.set_axisbelow(True);a.grid(axis="y")
    for k,(lab,m,c) in styles.items():
        if split=="external" and k in ("always_do","risk_only"):continue
        q=pol[k];xx=conv(q["updates"]); yy=q["pre_exceedances"]
        if split=="external":
            if k=="reactive":lab="R/P/AN"
            if k=="selective_25":lab="STARS/RN"
        a.scatter(xx,yy,marker=m,s=118 if k=="selective_25" else 34,
                  color=c,edgecolor="white",linewidth=.5,zorder=4)
        dx,dy=offsets[split][k]
        a.annotate(lab,(xx,yy),xytext=(dx,dy),textcoords="offset points",
                   color=BLUE if k=="selective_25" else DARK,fontsize=7.4,
                   fontweight="bold" if k=="selective_25" else "normal")
    a.set_title(name);a.set_xlabel("Update overhead (%)")
    a.set_ylabel("Pre-update exceedances")
    if split=="test":
        a.set_xlim(-.17,2.22);a.set_ylim(2641,2660)
        a.set_yticks([2642,2646,2650,2654,2658])
    else:
        a.set_xlim(-.15,1.08);a.set_ylim(88,112)
        a.set_yticks([90,95,100,105,110])
fig.subplots_adjust(left=.135,right=.97,bottom=.22,top=.86,wspace=.63)
save(fig,"sync_tradeoffs")

# 3. All policies that invoke the predictor in the six-policy series.
# A log position chart (not a truncated bar chart) conveys the orders
# of magnitude. Zero-inference policies are documented in the caption.
with (E/"esp32_summary.csv").open() as f: rows=list(csv.DictReader(f))
by={(r["dataset"],int(r["mode"])):r for r in rows}
fig,ax=plt.subplots(1,2,figsize=(4.75,2.15),sharey=True)
modes=[0,2,3,5]
labs=["STARS","Risk only","Always NN\n(same)","Always NN\n(cal.)"]
y=np.arange(4)
for a,site in zip(ax,["Oman","GAIN"]):
    a.set_xscale("log");a.set_xlim(10,250000)
    a.grid(axis="x",which="major");a.set_axisbelow(True)
    for i,mode in enumerate(modes):
        n=int(by[(site,mode)]["nn_calls"])
        col=BLUE if mode==0 else (ORANGE if mode in (3,5) else GRAY)
        a.scatter(n,i,s=46 if mode==0 else 32,marker="D" if mode==0 else "o",
                  color=col,zorder=4,edgecolor="white",linewidth=.4)
        dx=-5 if n>10000 else 5;ha="right" if n>10000 else "left"
        a.annotate(f"{n:,}",(n,i),xytext=(dx,5),textcoords="offset points",
                   ha=ha,fontsize=7.4,fontweight="bold" if mode==0 else "normal")
    a.set_title(site);a.set_xlabel("Neural calls (log scale)")
    a.set_yticks(y,labs);a.set_ylim(3.45,-.55)
    a.set_xticks([10,100,1000,10000,100000],["10","100","1k","10k","100k"])
    a.tick_params(axis="x",labelsize=6.8)
    a.tick_params(axis="y",length=0)
fig.subplots_adjust(left=.23,right=.98,bottom=.24,top=.87,wspace=.19)
save(fig,"inference_ablation")

# 4. Separate fixed-frequency campaign: not mixed with prior 240 MHz runs.
with (E/"multifrequency_frequency_comparison.csv").open() as f: r=list(csv.DictReader(f))
fig,ax=plt.subplots(1,2,figsize=(4.75,2.23),sharey=True)
for a,site in zip(ax,["Oman","GAIN"]):
    rr=sorted([q for q in r if q["dataset"]==site],key=lambda q:int(q["cpu_mhz"]))
    freqs=[int(q["cpu_mhz"]) for q in rr]
    for key,col,marker,ls,lab in [("STARS_median_us",BLUE,"D","-","STARS"),("Always_NN_median_us",ORANGE,"o","--","Always NN (cal.)")]:
        ys=[float(q[key]) for q in rr]
        a.plot(freqs,ys,marker=marker,ls=ls,color=col,lw=1.6,ms=4,label=lab)
        for index,(x0,y0) in enumerate(zip(freqs,ys)):
            # Keep labels away from panel edges.
            off=(0,6);halign="center"
            if index==0:off=(3,6);halign="left"
            if index==2:off=(-3,6);halign="right"
            a.annotate(f"{y0:.0f}",(x0,y0),xytext=off,textcoords="offset points",
                       ha=halign,fontsize=7.2,color=col)
    a.set_ylim(0,750);a.set_xlim(66,254);a.set_xticks(freqs)
    a.set_xlabel("CPU frequency (MHz)");a.set_title(site)
    a.grid(axis="y");a.set_axisbelow(True)
ax[0].set_ylabel("Median decision latency (µs)")
handles,labels=ax[0].get_legend_handles_labels()
fig.legend(handles,labels,loc="lower center",bbox_to_anchor=(.5,.005),
           frameon=False,ncol=2,handlelength=2.1)
fig.subplots_adjust(left=.15,right=.98,bottom=.30,top=.87,wspace=.15)
save(fig,"cpu_frequency_latency")
