#!/usr/bin/env python3
"""Indirect sex-age standardisation with estimated district examinee age composition.

District examinee totals by sex are observed; their age mix is not. It is estimated as
registered population (sex, 5-year age) x national screening uptake (sex, age), rescaled to
the observed district-sex totals. National sex-age treated proportions are then applied and
expected counts are rescaled within each year to the national total.

Inputs
  --counts       csv: year,sigungu_cd,key,cases,offset,n_<male>,n_<female>,d_<male>,d_<female>
                 (sex suffixes as in the source tables)
  --population   csv: year,key,sex,0-19,20-24,...,80-84,85+
  --national-dir folder with DT_35007_N106_national_long.csv and DT_35007_N099_national_long.csv
                 (columns year,sex,age,grp,value)
Output columns: E_std (main), E_flat (sensitivity: resident age mix 20+, no uptake weights)
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ap=argparse.ArgumentParser()
for x in ("--counts","--population","--national-dir","--out"): ap.add_argument(x,required=True)
a=ap.parse_args()
p=pd.read_csv(a.counts,dtype={"sigungu_cd":str})
g=pd.read_csv(a.population)

BANDS=['0-19']+[f'{lo}-{lo+4}' for lo in range(20,85,5)]+['85+']
SEXES=['남자','여자']
def band(age):
 a=age.replace(' ','')
 if a=='19세이하':return '0-19'
 if a=='85세이상':return '85+'
 if a.endswith('세') and '~' in a:return a[:-1].replace('~','-')
 return None
matrices={}
for kind,tbl,grp in [('numerator','DT_35007_N106','고혈압'),('denominator','DT_35007_N099','계')]:
 n=pd.read_csv(Path(a.national_dir)/(tbl+'_national_long.csv'));n=n[n.grp.eq(grp)&n.year.between(2011,2024)].copy();n['band']=n.age.map(band)
 total=n[n.age.eq('계')&n.sex.isin(SEXES)].set_index(['year','sex']).value
 z=n[n.band.notna()&n.sex.isin(SEXES)]
 assert not z.duplicated(['year','sex','band']).any()
 matrix=z.pivot(index=['year','sex'],columns='band',values='value')[BANDS]
 assert matrix.notna().all().all() and ((matrix.sum(axis=1)-total).abs()<=1).all()
 matrices[kind]=matrix
EX=matrices['denominator']; CASE=matrices['numerator']; RATE=CASE/EX
assert (CASE<=EX).all().all() and (EX>0).all().all()

NATPOP=g.groupby(['year','sex'])[BANDS].sum();UPT=EX/NATPOP
E=np.zeros(len(p));Epop=np.zeros(len(p));Esexx=np.zeros(len(p))
for sex in SEXES:
 x=p[['year','key']].merge(g[g.sex.eq(sex)],on=['year','key'],validate='one_to_one',how='left')
 assert x[BANDS].notna().all().all()
 raw=x[BANDS].to_numpy()*UPT.xs(sex,level='sex').loc[x.year].to_numpy()
 assert (raw.sum(axis=1)>0).all()
 exam=raw*(p['d_'+sex].to_numpy()/raw.sum(axis=1))[:,None]
 assert np.allclose(exam.sum(axis=1),p['d_'+sex])
 E+=(exam*RATE.xs(sex,level='sex').loc[x.year].to_numpy()).sum(axis=1)
 Epop+=(x[BANDS].to_numpy()*(CASE/NATPOP).xs(sex,level='sex').loc[x.year].to_numpy()).sum(axis=1)
 rate_sex=p.groupby('year')['n_'+sex].sum()/p.groupby('year')['d_'+sex].sum()
 Esexx+=p['d_'+sex]*p.year.map(rate_sex)
for name,values in [('E_std',E),('E_pop',Epop),('E_sex',Esexx)]:
 z=pd.Series(np.asarray(values),index=p.index)
 p[name]=z*p.groupby('year').cases.transform('sum')/z.groupby(p.year).transform('sum')
 assert (p[name]>0).all() and np.allclose(p.groupby('year')[name].sum(),p.groupby('year').cases.sum())
# sensitivity: district examinee age mix = resident age mix (20+), no national participation weighting
Ef=np.zeros(len(p))
for sex in SEXES:
 x=p[['year','key']].merge(g[g.sex.eq(sex)],on=['year','key'],validate='one_to_one',how='left')
 w=x[BANDS[1:]].to_numpy(float); w=w/w.sum(axis=1)[:,None]
 Ef+=p['d_'+sex].to_numpy()*(w*RATE.xs(sex,level='sex')[BANDS[1:]].loc[x.year].to_numpy()).sum(axis=1)
z=pd.Series(Ef,index=p.index); p['E_flat']=z*p.groupby('year').cases.transform('sum')/z.groupby(p.year).transform('sum')
p[['year','sigungu_cd','E_std','E_flat','cases']].to_csv(a.out,index=False)
