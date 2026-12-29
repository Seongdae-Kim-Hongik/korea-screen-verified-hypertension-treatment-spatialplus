"""Figures 1 and 2 from the model outputs and yearly metrics.
Usage: python3 make_figures.py results_dir region_index.csv districts.shp out_dir"""
import sys, json, numpy as np, pandas as pd, geopandas as gpd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.colors as mc
from matplotlib.patches import Patch
F,IDX,SHP,O=sys.argv[1:5]   # results folder, region index csv, district shapefile, output folder
idx=pd.read_csv(IDX,dtype={"sigungu_cd":str})
g=gpd.read_file(SHP); g["sigungu_cd"]=g["sigungu_cd"].astype(str).str.strip()
g=g.merge(idx[["sigungu_cd","region_id"]],on="sigungu_cd").merge(pd.read_csv(F+"/INLA_District_SpatialRR.csv"),on="region_id")
assert len(g)==229
S=json.load(open(F+"/00_REFORM_MASTER_NUMBERS_HTNT.json"))
Y=pd.DataFrame(S["yearly_metrics"])
FE=pd.read_csv(F+"/INLA_AllModels_FixedEffects.csv")
navy,teal,red,pur,amb="#1B4F72","#117A65","#B03A2E","#6C3483","#D68910"
def north(a): a.annotate("N",xy=(.91,.94),xytext=(.91,.80),xycoords="axes fraction",ha="center",va="center",fontsize=13,fontweight="bold",arrowprops=dict(arrowstyle="-|>,head_width=0.45,head_length=0.7",lw=2.2,color="#111"))
def lab(a,t,x=-.04,y=1.04): a.text(x,y,t,transform=a.transAxes,fontsize=18,fontweight="bold",va="top")
def ttl(a,t): a.set_title(t,fontsize=11,fontweight="bold",pad=8)
# Figure 1
fig=plt.figure(figsize=(14.6,11.4),dpi=300)
gs=fig.add_gridspec(2,2,height_ratios=[1.18,1],hspace=.3,wspace=.22,left=.06,right=.95,top=.95,bottom=.06)
a=fig.add_subplot(gs[0,0])
lo,hi=np.percentile(g.adj_RR,[2,98]); d=max(1-lo,hi-1,.15)
nm=mc.TwoSlopeNorm(vmin=1-d,vcenter=1,vmax=1+d)
g.plot(column="adj_RR",ax=a,cmap="RdYlBu_r",norm=nm,linewidth=.18,edgecolor="#444")
cb=fig.colorbar(plt.cm.ScalarMappable(cmap="RdYlBu_r",norm=nm),ax=a,fraction=.036,pad=.02,shrink=.78)
cb.set_label("Adjusted spatial relative rate (BYM2, M1)",fontsize=9,fontweight="bold"); north(a); a.set_axis_off(); ttl(a,"Adjusted spatial relative rate, 229 districts"); lab(a,"A")
a=fig.add_subplot(gs[0,1])
cls=np.where(g.adj_exc_prob>.95,0,np.where(g.adj_exc_prob<.05,2,1)); cols=[red,"#D6EAF8",navy]
g.plot(color=[cols[c] for c in cls],ax=a,linewidth=.18,edgecolor="#444"); north(a); a.set_axis_off()
n=[(cls==k).sum() for k in range(3)]; print("classes",n)
a.legend(handles=[Patch(fc=cols[0],ec="#333",label=f"P > 0.95 (n = {n[0]})"),Patch(fc=cols[1],ec="#333",label=f"Neither (n = {n[1]})"),Patch(fc=cols[2],ec="#333",label=f"P < 0.05 (n = {n[2]})")],loc="upper center",bbox_to_anchor=(.5,-.01),ncol=3,fontsize=8.5,frameon=False)
ttl(a,"Posterior classification of adjusted relative rate"); lab(a,"B")
a=fig.add_subplot(gs[1,0])
a.fill_between(Y.year,Y.moran_null_lo,Y.moran_null_hi,color="#AEB6BF",alpha=.35,label="Null 95% permutation band")
a.plot(Y.year,Y.moran_I,"-o",color=navy,lw=2.3,ms=5.5,label="Observed Moran's I"); a.axhline(0,color="#666",ls="--",lw=1)
a.set_ylim(-.15,.85); a.set_xlabel("Year",fontweight="bold"); a.set_ylabel("Global Moran's I",fontweight="bold"); a.legend(loc="upper left",frameon=False,fontsize=8.5); ttl(a,"Annual spatial autocorrelation"); lab(a,"C",-.1,1.06)
a=fig.add_subplot(gs[1,1])
l1=a.plot(Y.year,Y.p90_p10,"-s",color=red,lw=2.2,ms=5.5,label="P90/P10 ratio (left axis)")
a.set_ylim(1.20,1.58); a.set_ylabel("P90/P10 ratio",color=red,fontweight="bold"); a.tick_params(axis="y",labelcolor=red); a.set_xlabel("Year",fontweight="bold")
b=a.twinx(); l2=b.plot(Y.year,Y.ci_deprivation*100,"--^",color=teal,lw=2,ms=5.5,label="Deprivation concentration index x100 (right axis)")
b.axhline(0,color=teal,ls=":",lw=.9); b.set_ylim(-2,2); b.set_ylabel("Deprivation concentration index (x100)",color=teal,fontweight="bold"); b.tick_params(axis="y",labelcolor=teal)
a.legend(l1+l2,[x.get_label() for x in l1+l2],loc="upper left",frameon=False,fontsize=8.5); ttl(a,"Relative dispersion and deprivation gradient"); lab(a,"D",-.1,1.06)
fig.savefig(O+"/Figure1.png",dpi=300); plt.close(fig)
# Figure 2
NM={"university_graduate_share":"University graduates (%)","general_recipient_rate":"Social welfare recipients (%)","urban_population_share":"Urban population share (%)","screening_uptake":"General screening uptake (%)","public_sport_fac_per100k":"Public sports facilities (/100k)","sex_ratio":"Sex ratio (males/100 females)","physicians_per_1000":"Physicians per 1,000","walking_rate":"Walking practice (%)","smoking_rate":"Current smoking (%)","fiscal_autonomy":"Fiscal autonomy (%)","pop80_share":"Population aged 80+ (%)","high_risk_drinking":"High-risk drinking (%)"}
terms=list(NM); yp=np.arange(len(terms))[::-1]
def get(model,pref):
    s=FE[FE.model==model].set_index("term"); return [s.loc[pref+t] for t in terms]
def forest(a,rows,off,col,mk,label):
    for y,r in zip(yp,rows):
        a.errorbar(r.rr,y+off,xerr=[[r.rr-r.rr_lcl],[r.rr_ucl-r.rr]],fmt=mk,color=col,ms=5,lw=1.5,capsize=2.2,label=label if y==yp[0] else "")
fig=plt.figure(figsize=(14.8,11.4),dpi=300)
gs=fig.add_gridspec(2,2,hspace=.34,wspace=.55,left=.17,right=.96,top=.95,bottom=.07)
for k,(title,spec,xl) in enumerate([("Models M1 and M3 (Spatial+)",[("M1_Main_BYM2","",.17,navy,"o","M1 main BYM2"),("M3_SpatialPlus","splus_",-.17,red,"^","M3 Spatial+")],None),
  ("Mundlak decomposition (M4)",[("M4_WithinBetween_Mundlak","btw_",.17,pur,"D","Between-district"),("M4_WithinBetween_Mundlak","wth_",-.17,amb,"o","Within-district")],None)]):
    a=fig.add_subplot(gs[0,k]); a.axvline(1,color="#555",ls="--",lw=1.1)
    for m,p,off,c,mk,l in spec: forest(a,get(m,p),off,c,mk,l)
    a.set_yticks(yp); a.set_yticklabels([NM[t] for t in terms],fontsize=8.8)
    a.set_xlabel("Incidence rate ratio per 1 SD (95% CrI)",fontweight="bold"); ttl(a,title); a.legend(loc="upper center",bbox_to_anchor=(.5,-.12),ncol=2,frameon=False,fontsize=8.5); lab(a,"AB"[k],-.38 ,1.07)
a=fig.add_subplot(gs[1,0]); a.plot(Y.year,Y.nat_level/1e6,"-o",color=navy,lw=2.3,ms=5.5)
a.set_xlabel("Year",fontweight="bold"); a.set_ylabel("Annual treated examinees (millions)",fontweight="bold"); ttl(a,"National annual treated examinees"); lab(a,"C",-.14,1.07)
P=S["pareto"]; a=fig.add_subplot(gs[1,1])
x=np.array(P["cum_dist_pct"]); y=np.array(P["cum_excess_pct"])
a.plot([0,100],[0,100],"--",color="#7F8C8D",lw=1.3,label="Equal distribution"); a.fill_between(x,x,y,color=teal,alpha=.22); a.plot(x,y,color=teal,lw=2.5,label="Observed excess curve")
a.scatter([10],[P["top10_capture_pct"]],color=red,s=55,zorder=5,label="Top 10% of districts"); a.scatter([20],[P["top20_capture_pct"]],color=navy,s=55,zorder=5,label="Top 20% of districts")
a.set_xlim(0,100); a.set_ylim(0,102); a.set_xlabel("Cumulative % of districts (ranked by excess)",fontweight="bold"); a.set_ylabel("Cumulative % of national excess",fontweight="bold")
a.legend(loc="lower right",frameon=False,fontsize=8.5); ttl(a,"Concentration of excess treated examinees"); lab(a,"D",-.14,1.07)
fig.savefig(O+"/Figure2.png",dpi=300)
from PIL import Image
for n in (1,2): Image.open(f"{O}/Figure{n}.png").convert("RGB").save(f"{O}/Figure{n}.jpg",quality=95,dpi=(300,300))
