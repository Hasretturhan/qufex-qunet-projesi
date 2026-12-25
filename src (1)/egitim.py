"""Eğitim, test ve sonuçların Drive'a kaydı."""
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from modeller import model_kur, param_sayisi
from olcutler import iou, yumusak_iou
from veri import veri_ac, veri_yukle

AYAR = {"fruitseg30": (10, 64), "ph2": (20, 18), "isbi2012": (25, 32)}   # epoch, batch


def deney_adi(model, kat, tohum, olcek=""):
    return "_".join(p for p in (olcek, model, f"kat{kat}", f"tohum{tohum}") if p)


@torch.no_grad()
def tahmin_et(model, X, batch):
    model.eval()
    return torch.cat([torch.sigmoid(model(x)) for x in X.split(batch)])


def deney(veri, model, kok, kat=1, tohum=0, olcek="medium", epoch=None, yerel="/content/veri"):
    """Bir modeli eğitir, test eder, kaydeder. Sonuç zaten varsa atlar."""
    olcek = olcek if veri == "fruitseg30" else ""
    klasor = Path(kok) / "sonuclar" / veri
    klasor.mkdir(parents=True, exist_ok=True)
    tablo, ad = klasor / "sonuclar.csv", deney_adi(model, kat, tohum, olcek)
    if tablo.exists():
        with open(tablo) as f:
            if any(r["deney"] == ad for r in csv.DictReader(f)):
                print("zaten var, atlandı:", ad)
                return
    varsayilan, batch = AYAR[veri]
    epoch = epoch or varsayilan
    random.seed(tohum); np.random.seed(tohum); torch.manual_seed(tohum)

    Xe, Ye, Xt, Yt = veri_yukle(veri, veri_ac(veri, kok, yerel), kat)
    ag = model_kur(model, veri, olcek)
    print(f"\n{veri} / {ad}: {param_sayisi(ag)} parametre")
    opt = torch.optim.Adam([p for p in ag.parameters() if p.requires_grad], lr=1e-3)
    t0, kayiplar = time.time(), []
    for e in range(1, epoch + 1):
        ag.train()
        toplam = 0.0
        for idx in torch.randperm(len(Xe)).split(batch):
            kayip = F.binary_cross_entropy_with_logits(ag(Xe[idx]), Ye[idx])
            opt.zero_grad(); kayip.backward(); opt.step()
            toplam += kayip.item() * len(idx)
        kayiplar.append(toplam / len(Xe))
        print(f"  epoch {e:2d}/{epoch}  eğitim kaybı {kayiplar[-1]:.4f}  süre {time.time() - t0:.0f} sn")

    P = tahmin_et(ag, Xt, batch)              # test kümesi yalnız burada kullanılır
    satir = dict(deney=ad, model=model, olcek=olcek, kat=kat, tohum=tohum, epoch=epoch,
                 param=param_sayisi(ag), sure_sn=round(time.time() - t0),
                 iou=round(iou(P, Yt), 5), yumusak_iou=round(yumusak_iou(P, Yt), 5))
    torch.save(ag.state_dict(), klasor / f"{ad}.pt")
    np.savez_compressed(klasor / f"{ad}.npz", kayip=np.array(kayiplar), tahmin=P[:12].numpy())
    yeni = not tablo.exists()
    with open(tablo, "a", newline="") as f:
        w = csv.DictWriter(f, satir)
        if yeni:
            w.writeheader()
        w.writerow(satir)
    print(f"  TEST  IoU {satir['iou']:.4f}   yumuşak IoU {satir['yumusak_iou']:.4f}")
