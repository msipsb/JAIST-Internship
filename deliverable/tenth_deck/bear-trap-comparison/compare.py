"""Bear Trap: 1,800 replayed Hunter games per version against the 4,500 stored ones.
global = the card works as printed (used). nothing = the card does nothing.
Usage: python compare.py <path to the stored out/features.csv>"""
import os, sys
import pandas as pd, numpy as np
from scipy.stats import chi2
old=pd.read_csv(sys.argv[1]); old=old[old.deck=="MidrangeSecretHunter"]
F=[c for c in old if c.startswith(("ch_","raw_"))]+["won","n_turns_total"]
k=["style","opp_style","opp_deck"]; T={m:pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{m}.csv.gz")) for m in ["global","nothing"]}
sd=old[F].std()
def stats(a,b):
    ga,gb=a.groupby(k)[F],b.groupby(k)[F]
    va,vb=old.groupby(k)[F].var(),old.groupby(k)[F].var()
    d=(ga.mean()-gb.mean()); se=np.sqrt((va/ga.count()+vb/gb.count()).sum())/len(d)
    return d.mean()/sd, d.mean()/se
D={m:stats(T[m],old) for m in T}; D["global-nothing"]=stats(T["global"],T["nothing"])
t=pd.DataFrame({f"{m} {w}":D[m][i] for m in D for i,w in enumerate(["d","z"])})
print(t.round(3).to_string()); print((t.filter(like=" z")**2).mean())
for m in T: print(m,len(T[m]),T[m].won.mean(),"old",old.won.mean())
# Discriminant: project the difference between versions, see where old lies (0=nothing, 1=global)
Z=lambda d:((d[F]-old[F].mean())/sd).fillna(0)
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as L
X=pd.concat([Z(T["nothing"]),Z(T["global"])]); y=np.r_[np.zeros(len(T["nothing"])),np.ones(len(T["global"]))]
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import roc_auc_score
l=L(solver="lsqr",shrinkage="auto"); s=cross_val_predict(l,X,y,cv=10,method="decision_function"); print("AUC global vs nothing",roc_auc_score(y,s))
so=l.fit(X,y).decision_function(Z(old)); a,b=s[y==0].mean(),s[y==1].mean(); print("old position (0 nothing, 1 global)",(so.mean()-a)/(b-a),"+-",np.sqrt(s.var()*(1/len(y)*2+1/len(so)))/(b-a))
