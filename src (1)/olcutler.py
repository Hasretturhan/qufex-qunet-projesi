"""IoU ölçütleri. P: olasılıklar, Y: gerçek maske; ikisi de (B, 1, H, W)."""


def _iou(p, y, eksen):
    kesisim = (p * y).sum(eksen)
    birlesim = p.sum(eksen) + y.sum(eksen) - kesisim
    return kesisim / birlesim.clamp_min(1e-7)


def iou(P, Y, esik=0.5):
    """Standart IoU: 0.5 eşiği uygulanır, görüntü başına hesaplanıp ortalanır."""
    return _iou((P > esik).float(), Y, (1, 2, 3)).mean().item()


def yumusak_iou(P, Y):
    """Makalenin PH2 ve ISBI tablolarındaki ölçüt: eşik yok, bütün pikseller birlikte."""
    return _iou(P, Y, (0, 1, 2, 3)).item()
