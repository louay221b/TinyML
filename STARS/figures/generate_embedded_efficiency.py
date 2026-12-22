from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, FixedLocator
import numpy as np
BASE=Path(__file__).resolve().parents[1]/'evidence'
OUT=Path(__file__).resolve().parent
with (BASE/'esp32_summary.csv').open() as f:
    data={(row['dataset'], int(row['mode'])):row for row in csv.DictReader(f)}
with (BASE/'multifrequency_frequency_comparison.csv').open() as f:
    freq={(row['dataset'],int(row['cpu_mhz'])):row for row in csv.DictReader(f)}
assert len(data)==12 and len(freq)==6
assert all(int(data[(s,m)]['nn_calls'])==0 for s in ('Oman','GAIN') for m in (1,4))
# This compact figure keeps the two experiments separate: panel A uses the
# original six-policy campaign, B the independently verified frequency sweep.
C={'Oman':'#16628A','GAIN':'#B96719'}
M={'Oman':'o','GAIN':'D'}
DARK='#183649'
plt.rcParams.update({
    'font.family':'DejaVu Sans','font.size':8.2,
    'axes.labelsize':8.2,'axes.titlesize':9,'axes.titleweight':'bold',
    'xtick.labelsize':7.6,'ytick.labelsize':7.7,'legend.fontsize':7.5,
    'axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#778896','axes.linewidth':.65,
    'xtick.color':DARK,'ytick.color':DARK,'axes.labelcolor':DARK,
    'text.color':DARK,'pdf.fonttype':42,'savefig.facecolor':'white',
    'figure.facecolor':'white','grid.color':'#DCE3E7','grid.linewidth':.55
})
fig=plt.figure(figsize=(4.80,2.70))
a=fig.add_axes([.159,.255,.340,.585])
b=fig.add_axes([.637,.255,.345,.585])
modes=[0,2,3,5]
labels=['STARS','Risk only','Always NN\n(same)','Always NN\n(cal.)']
y=np.arange(4)
a.set_title('(a) Neural calls',pad=7)
a.set_xscale('log');a.set_xlim(9,220000)
a.set_ylim(3.48,-.5)
a.set_yticks(y,labels)
for tick in a.get_yticklabels():
    if tick.get_text()=='STARS':tick.set_fontweight('bold')
a.set_xticks([10,100,1000,10000,100000],['10','100','1k','10k','100k'])
a.xaxis.set_minor_locator(NullLocator())
a.grid(axis='x',which='major');a.set_axisbelow(True)
a.set_xlabel('Calls (log scale)',labelpad=4)
a.tick_params(axis='y',length=0,pad=3);a.tick_params(axis='x',length=3,pad=3)
for i,mode in enumerate(modes):
    for s,dy in [('Oman',-.17),('GAIN',.17)]:
        v=int(data[s,mode]['nn_calls'])
        yy=i+dy
        a.scatter(v,yy,s=24,marker=M[s],facecolor='white' if s=='GAIN' else C[s],edgecolor=C[s],linewidth=.85,zorder=4,clip_on=False)
        align='right' if v>20000 else 'left'
        dx=-4 if align=='right' else 4
        a.annotate(f'{v:,}',(v,yy),xytext=(dx,0),textcoords='offset points',
            ha=align,va='center',fontsize=7.1,color=C[s],
            fontweight='bold' if mode==0 else 'normal',clip_on=False)
b.set_title('(b) Median latency',pad=7)
b.set_xlim(66,254);b.set_ylim(0,760);b.set_xticks([80,160,240]);b.set_yticks([0,200,400,600])
b.grid(axis='y');b.set_axisbelow(True)
b.set_xlabel('CPU frequency (MHz)',labelpad=4)
b.set_ylabel('Latency (µs)',labelpad=4)
for s in ('Oman','GAIN'):
    for k,ls in [('STARS_median_us','-'),('Always_NN_median_us','--')]:
        xs=[80,160,240]
        ys=[float(freq[s,x][k]) for x in xs]
        b.plot(xs,ys,color=C[s],ls=ls,marker=M[s],lw=1.45,markeredgewidth=.85,
               markersize=4.2,markerfacecolor='white' if s=='GAIN' else C[s],zorder=4 if s=='GAIN' else 3)
# Direct endpoint labels make comparison readable without crowding all four curves.
# All exact latency values are retained in the source CSV; text already gives key endpoints.
for s,k,xy,off,va in [
    ('Oman','STARS_median_us',80,(5,-4),'top'),
    ('GAIN','STARS_median_us',80,(5,4),'bottom'),
    ('Oman','STARS_median_us',240,(-3,-4),'top'),
    ('GAIN','STARS_median_us',240,(-3,4),'bottom'),
    ('Oman','Always_NN_median_us',80,(4,-10),'top'),
    ('GAIN','Always_NN_median_us',80,(4,4),'bottom'),
    ('Oman','Always_NN_median_us',240,(-2,-4),'top'),
    ('GAIN','Always_NN_median_us',240,(-2,4),'bottom'),
    ('Oman','STARS_median_us',160,(0,-5),'top'),
    ('GAIN','STARS_median_us',160,(0,5),'bottom'),
    ('Oman','Always_NN_median_us',160,(0,-5),'top'),
    ('GAIN','Always_NN_median_us',160,(0,5),'bottom')]:
    v=freq[s,xy][k]
    b.annotate(f'{float(v):.0f}',(xy,float(v)),xytext=off,textcoords='offset points',
               ha='left' if xy==80 else ('right' if xy==240 else 'center'),va=va,color=C[s],fontsize=7.1)
# Shared site and policy keys; site is encoded by marker and color, policy by line style.
site_handles=[Line2D([],[],ls='none',marker=M[s],ms=5,mec=C[s],mfc='white' if s=='GAIN' else C[s],color=C[s],label=s) for s in ('Oman','GAIN')]
mode_handles=[Line2D([],[],color=DARK,lw=1.3,ls=ls,label=lab) for ls,lab in [('-','STARS'),('--','Always NN (cal.)')]]
fig.legend(handles=site_handles+mode_handles,loc='lower center',bbox_to_anchor=(.5,.018),ncol=4,
           frameon=False,handlelength=1.8,handletextpad=.45,columnspacing=.95)
fig.savefig(OUT/'STARS_Embedded_Efficiency.pdf')
fig.savefig(OUT/'STARS_Embedded_Efficiency.png',dpi=420)
print('Panel (a):')
for z in modes:print(z, {s:int(data[s,z]['nn_calls']) for s in ('Oman','GAIN')})
print('Panel (b):')
for s in ('Oman','GAIN'):print(s,[(x,float(freq[s,x]['STARS_median_us']),float(freq[s,x]['Always_NN_median_us'])) for x in (80,160,240)])
