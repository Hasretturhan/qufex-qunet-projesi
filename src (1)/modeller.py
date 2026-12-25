"""QuFeX katmanı, U-Net ve Qu-Net modelleri."""
import pennylane as qml
import torch
import torch.nn as nn

from devre import qufex_devresi

# ad: (yama, karıştırılan harita, filtre) -- "yama pikseli - filtre - harita"
QUNETLER = {
    "4-1-1": ((2, 2), 1, 1), "4-2-1": ((2, 2), 1, 2),
    "4-1-2": ((2, 2), 2, 1), "4-2-2": ((2, 2), 2, 2),
    "6-1-1": ((3, 2), 1, 1), "6-2-1": ((3, 2), 1, 2), "6-1-2": ((3, 2), 2, 1),
    "12-1-1": ((3, 4), 1, 1), "12-2-1": ((3, 4), 1, 2),
}
FRUIT = {"tiny": ((4, 4, 8, 8, 8), 4), "small": ((4, 8, 8, 8, 16), 8),
         "medium": ((8, 8, 8, 16, 16), 16)}


class QuFeX(nn.Module):
    """(B, C, H, W) -> (B, C*filtre_sayisi, H, W); her filtre için y = Q(x) + x.

    yama      : (h, w) uzamsal yama boyutu
    karistir  : aynı devreye birlikte giren özellik haritası sayısı
    Kübit sayısı = h * w * karistir
    """

    def __init__(self, yama=(2, 2), karistir=2, filtre_sayisi=1):
        super().__init__()
        self.yama, self.m = yama, karistir
        self.n = yama[0] * yama[1] * karistir
        self.filtreler = nn.ModuleList(
            qml.qnn.TorchLayer(qufex_devresi(self.n, f + 1), {"w0": 2, "w1": 2})
            for f in range(filtre_sayisi)
        )

    def forward(self, x):
        B, C, H, W = x.shape
        h, w = self.yama
        m = self.m
        if H % h or W % w or C % m:
            raise ValueError(f"{(C, H, W)} boyutu yama={self.yama}, karistir={m} ile bölünmüyor")
        # (B, C/m, m, H/h, h, W/w, w) -> her satır bir devrenin girdisi: (h, w, m)
        p = x.reshape(B, C // m, m, H // h, h, W // w, w)
        p = p.permute(0, 1, 3, 5, 4, 6, 2)
        sekil = p.shape
        p = p.reshape(-1, self.n)
        cikti = []
        for f in self.filtreler:
            q = f(p).to(x.dtype).reshape(sekil)
            q = q.permute(0, 1, 6, 2, 4, 3, 5).reshape(B, C, H, W)
            cikti.append(q + x)                       # artık (residual) bağlantı
        return torch.cat(cikti, dim=1)


def cift_conv(g, c, bn):
    k = []
    for i in range(2):
        k.append(nn.Conv2d(g if i == 0 else c, c, 3, padding=1))
        k.append(nn.ReLU())
        if bn:
            k.append(nn.BatchNorm2d(c))
    return nn.Sequential(*k)


class UNet(nn.Module):
    """darbogaz: 'conv'  -> klasik U-Net
                 'qufex' -> Qu-Net
                 'donuk' -> Qu-Net, kuantum açıları eğitilmez (ablasyon)
                 'yok'   -> darboğazda hiçbir işlem yok (ablasyon)"""

    def __init__(self, kanallar=(8, 16, 32, 16, 8), darbogaz="conv", yama=(2, 2),
                 karistir=2, filtre_sayisi=1, darbogaz_kanal=None, bn=False, giris=3):
        super().__init__()
        self.enc, c0 = nn.ModuleList(), giris
        for c in kanallar:
            self.enc.append(cift_conv(c0, c, bn))
            c0 = c
        self.havuz = nn.MaxPool2d(2)
        if darbogaz == "conv":
            ck = darbogaz_kanal or 2 * c0
            self.dar = nn.Sequential(nn.Conv2d(c0, ck, 3, padding=1), nn.ReLU())
            c0 = ck
        elif darbogaz in ("qufex", "donuk"):
            self.dar = QuFeX(yama, karistir, filtre_sayisi)
            if darbogaz == "donuk":
                self.dar.requires_grad_(False)
            c0 *= filtre_sayisi
        elif darbogaz == "yok":
            self.dar = nn.Identity()
        else:
            raise ValueError(darbogaz)
        self.up, self.dec = nn.ModuleList(), nn.ModuleList()
        for c in reversed(kanallar):
            self.up.append(nn.ConvTranspose2d(c0, c, 3, 2, padding=1, output_padding=1))
            self.dec.append(cift_conv(2 * c, c, bn))
            c0 = c
        self.son = nn.Conv2d(c0, 1, 1)
        for k in self.modules():                       # Keras varsayılan başlangıcı
            if isinstance(k, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.xavier_uniform_(k.weight)
                nn.init.zeros_(k.bias)

    def forward(self, x):
        atlama = []
        for e in self.enc:
            x = e(x)
            atlama.append(x)
            x = self.havuz(x)
        x = self.dar(x)
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), atlama.pop()], dim=1))
        return self.son(x)                             # logit; sigmoid kayıpta/ölçütte


def param_sayisi(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def model_kur(ad, veri, olcek="medium"):
    """ad: unet | yok | 4-1-2 gibi bir Qu-Net | donuk-4-1-2"""
    if veri == "fruitseg30":
        kanal, dar = FRUIT[olcek]
        ayar = dict(kanallar=kanal, darbogaz_kanal=dar)
    elif veri == "isbi2012":
        ayar = dict(kanallar=(8, 16, 32, 64, 8), bn=True)
    else:
        ayar = dict(kanallar=(8, 16, 32, 16, 8))
    if ad == "unet":
        return UNet(darbogaz="conv", **ayar)
    if ad == "yok":
        return UNet(darbogaz="yok", **ayar)
    tur = "donuk" if ad.startswith("donuk-") else "qufex"
    yama, karistir, filtre = QUNETLER[ad.removeprefix("donuk-")]
    return UNet(darbogaz=tur, yama=yama, karistir=karistir, filtre_sayisi=filtre, **ayar)
