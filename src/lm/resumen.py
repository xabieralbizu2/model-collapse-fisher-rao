"""Resumen del nivel 3 (media de las dos semillas). Salida: resumen_nivel3.csv"""
from pathlib import Path
import pandas as pd
RES = Path(__file__).resolve().parents[2] / "results" / "lm"
pd.set_option('display.width',250,'display.max_columns',30)
L=[]
for s,d in enumerate([RES / "semilla0", RES / "semilla1"]):
    for f,c in [("metrics_all_lam0.0.csv",""),("control_humano/metrics_all_lam0.0.csv","humano"),("metrics_all_lam1.0.csv","")]:
        x=pd.read_csv(f"{d}/{f}"); x.insert(0,"seed",s); x.insert(0,"control",c); L.append(x)
d=pd.concat(L)
m=["distinct2_ratio","distinct2_fixed_ratio","pred_entropy","ppl_human","unigram_dfr","mean_len","frac_trunc","human_stories_used"]
g=d.groupby(["control","mu","lam","gen"])[m]
r=g.mean(); r.to_csv(RES / "resumen_nivel3.csv"); print(r.round(3).to_string())
print(g.agg(lambda v:v.max()-v.min())[m[:5]].round(3).groupby(level=[0,1,2]).max())
print("min total",d.seconds.sum()/60); print(d.groupby("gen")[["sec_eval","sec_gen","sec_train"]].mean())
