"""Ringkasan penelitian tanpa baris per nasabah."""
from pathlib import Path
import json
import pandas as pd

def simpan_agregat(raw, df, folder, numerik, kategori):
    folder = Path(folder)
    df.groupby(["SEGMEN","NAMA_OUTLET","PUNYA_NO_HP"]).size().rename("JUMLAH").reset_index().to_csv(folder/"outlet.csv",index=False)
    df.groupby("SEGMEN")[numerik].quantile([.25,.5,.75]).rename_axis(["SEGMEN","q"]).to_csv(folder/"kuartil.csv")
    frames=[]
    for k in kategori + ["INSTANSIPENYALUR"]:
        x=df.groupby(["SEGMEN",k]).size().rename("n").reset_index().rename(columns={k:"nilai"})
        frames.append(x.assign(variabel=k))
    pd.concat(frames,ignore_index=True).to_csv(folder/"kategori.csv",index=False)
    by_acc=raw.groupby("ACCOUNT_NUMBER")
    stats = dict(baris=len(raw),atribut=raw.shape[1]-int("USIA" in raw),rekening=by_acc.ngroups,
        ulang=int((by_acc.size()>1).sum()), saldo_beda=int((by_acc["SALDO_MENGENDAP"].nunique()>1).sum()),
        multi_baris=int((raw.groupby("CIFBTN").size()>1).sum()),multi_rek=int((df.JUMLAH_REKENING>1).sum()),
        cif=len(df),outlet=raw.NAMA_OUTLET.nunique(),tanpa_hp_baris=int(raw.NO_HP.isna().sum()),
        tanpa_hp_cif=int((df.PUNYA_NO_HP==0).sum()),saldo_rendah=int((raw.SALDO_MENGENDAP<500000).sum()),
        median_saldo=float(raw.SALDO_MENGENDAP.median()),median_mutasi=float(raw.RATA_MUTASI_KREDIT.median()),
        modus={k:str(df[k].mode().iloc[0]) for k in kategori})
    (folder/"audit.json").write_text(json.dumps(stats,indent=2),encoding="utf-8")
