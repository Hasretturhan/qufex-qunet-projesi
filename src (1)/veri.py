"""Veri setlerini açar, okur ve eğitim/test olarak böler."""
import csv
import random
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

KLASOR = {"fruitseg30": "dataset_ori", "ph2": "ph2_dataset", "isbi2012": "dataset"}


def veri_ac(ad, kok, yerel="/content/veri"):
    """Drive'daki zip'i Colab'ın kendi diskine açar, veri klasörünü döndürür."""
    hedef = Path(yerel) / ad
    tamam = hedef / ".tamam"
    if not tamam.exists():
        with zipfile.ZipFile(Path(kok) / "veri" / f"{ad}.zip") as z:
            z.extractall(hedef)
        tamam.touch()
    return hedef / KLASOR[ad]


def dosya_ciftleri(ad, klasor, kat=1):
    """(eğitim, test) listeleri; her eleman (görüntü yolu, maske yolu)."""
    klasor = Path(klasor)
    if ad == "fruitseg30":                    # kat = rastgele bölme numarası
        cift = []
        for sinif in sorted(p for p in klasor.iterdir() if p.is_dir()):
            for g in sorted((sinif / "Images").glob("*.jpg")):
                cift.append((g, sinif / "Mask" / f"{g.stem}_mask.png"))
        random.Random(kat).shuffle(cift)
        n = round(0.8 * len(cift))
        return cift[:n], cift[n:]
    bolme = []                                # ph2: kat 1-5, isbi2012: yalnız kat 1
    for s in ("train", "val"):
        with open(klasor / "folds" / f"fold_{kat}_{s}.csv") as f:
            bolme.append([(klasor / "images" / r["image_filename"],
                           klasor / "masks" / r["mask_filename"]) for r in csv.DictReader(f)])
    return tuple(bolme)


def oku(yol, boyut, maske=False, kirp=None):
    im = Image.open(yol).convert("L" if maske else "RGB")
    im = im.resize((boyut[1], boyut[0]), Image.NEAREST if maske else Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32) / 255.0
    if kirp:
        u, s = (a.shape[0] - kirp[0]) // 2, (a.shape[1] - kirp[1]) // 2
        a = a[u:u + kirp[0], s:s + kirp[1]]
    return (a[None] > 0.5).astype(np.float32) if maske else a.transpose(2, 0, 1)


def veri_yukle(ad, klasor, kat=1):
    """X_egitim, Y_egitim, X_test, Y_test tensörlerini döndürür."""
    boyut, kirp = {"fruitseg30": ((64, 64), None), "ph2": ((192, 256), None),
                   "isbi2012": ((256, 256), (192, 256))}[ad]
    cikti = []
    for grup in dosya_ciftleri(ad, klasor, kat):
        cikti.append(torch.from_numpy(np.stack([oku(g, boyut, kirp=kirp) for g, _ in grup])))
        cikti.append(torch.from_numpy(np.stack([oku(m, boyut, True, kirp) for _, m in grup])))
    return cikti
