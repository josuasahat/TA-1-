"""Validasi lokal untuk simulasi banyak profil, tanpa identitas."""
from io import BytesIO
from zipfile import ZipFile, BadZipFile
import numpy as np
import pandas as pd

def muat_profil(nama, isi, meta):
    if len(isi)>5_000_000:
        raise ValueError("Ukuran berkas maksimal 5 MB.")
    try:
        if nama.lower().endswith(".xlsx"):
            with ZipFile(BytesIO(isi)) as z:
                if sum(i.file_size for i in z.infolist()) > 30_000_000:
                    raise ValueError("Berkas Excel terlalu besar setelah dibuka.")
            bb=pd.read_excel(BytesIO(isi),nrows=5001)
        else:
            bb=pd.read_csv(BytesIO(isi),nrows=5001,encoding="utf-8-sig",sep=None,engine="python")
    except Exception as exc:
        raise ValueError("File tidak dapat dibaca. Gunakan templat CSV atau XLSX berukuran kecil.") from exc
    if not 1<=len(bb)<=5000:
        raise ValueError("Gunakan 1 sampai 5.000 baris per berkas.")
    bb.columns=bb.columns.str.strip().str.upper()
    semua=meta["fitur_num"]+meta["fitur_kat"]
    wajib=[k for k in semua if k!="RASIO_SALDO_MUTASI"]
    if bb.columns.duplicated().any() or set(bb.columns)-set(semua):
        raise ValueError("Hanya gunakan kolom pada templat. Hapus identitas dan kolom lain sebelum mengunggah.")
    kurang=[k for k in wajib if k not in bb]
    if kurang:
        raise ValueError("Kolom yang perlu ditambahkan pada berkas Anda mencakup " + ", ".join(kurang) + ".")
    for k in meta["fitur_num"]:
        if k=="RASIO_SALDO_MUTASI": continue
        x=pd.to_numeric(bb[k],errors="coerce")
        bad=~np.isfinite(x)|(x<0)
        if k in ("RATA_MUTASI_KREDIT","SALDO_MENGENDAP","JUMLAH_REKENING","USIA"): bad|=x<=0
        if k in ("JUMLAH_REKENING","FREKUENSI_TRANSAKSI"): bad|=x%1!=0
        if k=="PUNYA_NO_HP": bad|=~x.isin([0,1])
        if k=="USIA": bad|=x>120
        if bad.any():
            raise ValueError(f"Periksa {k} di baris {int(bad.idxmax())+2}. Gunakan angka sesuai templat.")
        bb[k]=x
    if (bb.LAMA_NASABAH>bb.USIA).any():
        raise ValueError("Lama menjadi nasabah tidak boleh melebihi usia.")
    for k in meta["fitur_kat"]:
        bb[k]=bb[k].astype("string").str.strip().str.casefold().map({v.casefold():v for v in meta["pilihan_kat"][k]})
        if bb[k].isna().any():
            raise ValueError(f"Kategori {k} di baris {int(bb[k].isna().idxmax())+2} belum sesuai pilihan model.")
    bb["RASIO_SALDO_MUTASI"]=bb.SALDO_MENGENDAP/bb.RATA_MUTASI_KREDIT
    if not np.isfinite(bb[meta["fitur_num"]].to_numpy(dtype="float32")).all():
        raise ValueError("Nilai terlalu besar untuk model.")
    return bb[semua]
