"""Rapor için tablolar ve şekiller. sekil_* işlevleri PNG dosyası kaydeder."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def sonuclar(kok, veri, modeller, olcut="iou"):
    """Satır: (kat, tohum), sütun: model. Yalnız bütün modellerde olan satırlar kalır."""
    t = pd.read_csv(Path(kok) / "sonuclar" / veri / "sonuclar.csv")
    t = t[t.model.isin(modeller) & t.olcek.fillna("medium").isin(["medium", ""])]
    return t.pivot(index=["kat", "tohum"], columns="model", values=olcut).dropna()[modeller]


def ozet_tablosu(p):
    return pd.DataFrame({"n": p.count(), "ortalama": p.mean(), "std": p.std(),
                         "medyan": p.median(), "en düşük": p.min(), "en yüksek": p.max()}).round(4)


def fark_tablosu(p, model):
    """Aynı bölmedeki farklar (model - diğeri) ve Wilcoxon işaretli sıra testi."""
    satirlar = []
    for m in p.columns.drop(model):
        f = p[model] - p[m]
        satirlar.append({"karşılaştırma": f"{model} - {m}", "ort. fark": round(f.mean(), 4),
                         "medyan fark": round(f.median(), 4), "daha iyi": f"{(f > 0).sum()}/{len(f)}",
                         "p": round(wilcoxon(f).pvalue, 3)})
    return pd.DataFrame(satirlar).set_index("karşılaştırma")


def _kaydet(fig, kok, ad):
    klasor = Path(kok) / "rapor" / "sekiller"
    klasor.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(klasor / f"{ad}.png", dpi=200)
    print("kaydedildi:", klasor / f"{ad}.png")


def sekil_kutu(kok, p, baslik, ad):
    fig, ax = plt.subplots(figsize=(1.4 * p.shape[1] + 2, 4))
    ax.boxplot(p.values, showmeans=True)
    for i, m in enumerate(p.columns, 1):
        ax.plot(np.full(len(p), i) + np.linspace(-0.08, 0.08, len(p)), p[m], "o", ms=4, alpha=0.5)
    ax.set_xticks(range(1, p.shape[1] + 1), p.columns)
    ax.set_ylabel("IoU"); ax.set_title(baslik); ax.grid(axis="y", alpha=0.3)
    _kaydet(fig, kok, ad)


def sekil_kayip(kok, veri, modeller, katlar, baslik, ad, onek=""):
    """Katlar üzerinden ortalama eğitim kaybı eğrisi (tohum 0)."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m in modeller:
        k = np.stack([np.load(Path(kok) / "sonuclar" / veri / f"{onek}{m}_kat{i}_tohum0.npz")["kayip"]
                      for i in katlar])
        ax.plot(range(1, k.shape[1] + 1), k.mean(0), "o-", ms=3, label=m)
    ax.set_xlabel("epoch"); ax.set_ylabel("eğitim kaybı (BCE)")
    ax.set_title(baslik); ax.legend(); ax.grid(alpha=0.3)
    _kaydet(fig, kok, ad)


def sekil_ornek(kok, veri, modeller, Xt, Yt, kat, sira, ad, onek=""):
    """Test görüntüsü, gerçek maske ve tahminler. sira: ilk 12 test görüntüsünden numaralar."""
    fig, ax = plt.subplots(len(sira), 2 + len(modeller), figsize=(2.6 * (2 + len(modeller)), 2.3 * len(sira)))
    for r, i in enumerate(sira):
        ax[r, 0].imshow(Xt[i].permute(1, 2, 0)); ax[r, 1].imshow(Yt[i, 0], cmap="gray", vmin=0, vmax=1)
        for c, m in enumerate(modeller, 2):
            P = np.load(Path(kok) / "sonuclar" / veri / f"{onek}{m}_kat{kat}_tohum0.npz")["tahmin"][i, 0] > 0.5
            y = Yt[i, 0].numpy() > 0.5
            ax[r, c].imshow(P, cmap="gray", vmin=0, vmax=1)
            ax[r, c].set_xlabel(f"IoU {(P & y).sum() / max((P | y).sum(), 1):.2f}")
    for a, b in zip(ax[0], ["Görüntü", "Gerçek maske", *modeller]):
        a.set_title(b)
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([])
    _kaydet(fig, kok, ad)
