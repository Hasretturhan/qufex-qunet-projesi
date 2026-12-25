<div align="center">

# QuFeX / Qu-Net

**Hibrit kuantum-klasik görüntü bölütleme: yeniden uygulama ve ablasyon çalışması**

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![PennyLane](https://img.shields.io/badge/PennyLane-kuantum_simülasyon-6f42c1)
[![arXiv](https://img.shields.io/badge/arXiv-2501.13165-b31b1b)](https://arxiv.org/abs/2501.13165)

[Yöntem](#yöntem) · [Sonuçlar](#sonuçlar) · [Çalıştırma](#çalıştırma) · [Veri](#veri) · [Kaynak](#kaynak)

</div>

---

Bu proje, U-Net'in darboğazına küçük bir kuantum devre (QuFeX) yerleştiren **Qu-Net** modelini PyTorch ve PennyLane ile yeniden uygular. Özgün makaledeki U-Net karşılaştırmasına ek olarak şu soruyu sorar:

> **Başarı gerçekten kuantum devreden mi geliyor?**

**Kısa cevap:** Qu-Net, U-Net'e yakın veya biraz daha yüksek ortalama IoU verdi. Ancak incelenen ayarlarda kuantum açılarını eğitmenin ölçülebilir bir katkısı saptanmadı.

## Yöntem

```mermaid
flowchart LR
    A["Görüntü"] --> B["Encoder<br/>5 blok"]
    B --> C["Kuantum devre<br/>Q(x)"]
    B -->|"artık bağlantı: x"| D(("+"))
    C --> D
    D --> E["Decoder<br/>5 blok"]
    B -.->|"skip bağlantıları"| E
    E --> F["Maske"]
```

Devrede özellikler dönüş açısı olarak kodlanır, komşu kübitler dolaştırılır ve bütün kübitler ölçülür. Filtre başına yalnızca **4 eğitilebilir açı** vardır.

| Model | Darboğazda ne var | Sınadığı soru |
|:--|:--|:--|
| `unet` | Klasik evrişim | Klasik referans |
| `yok` | Hiçbir şey | Darboğaz katmanı gerekli mi? |
| `kopya` | Aynı haritalar iki kez, kuantum yok | Kazanç ek kanallardan mı geliyor? |
| `donuk` | QuFeX, açılar rastgele ve sabit | Açıları eğitmek fark yaratıyor mu? |
| **Qu-Net** | QuFeX, açılar eğitiliyor | Asıl yöntem |

Qu-Net, FruitSeg30'da 4 kübitli iki filtre (4-2-1), PH²'de 8 kübitli tek filtre (4-1-2) kullanır.

## Sonuçlar

Test IoU, 0,5 eşik, ortalama ± standart sapma:

| Model | FruitSeg30 <br> 10 bölme | PH² <br> 5 kat, 2 tohum |
|:--|:--:|:--:|
| `unet` | 0,909 ± 0,013 | 0,750 ± 0,045 |
| `yok` | 0,902 ± 0,004 | 0,770 ± 0,029 |
| `kopya` | 0,908 ± 0,007 | – |
| `donuk` | 0,911 ± 0,007 | 0,784 ± 0,007 |
| **Qu-Net** | 0,909 ± 0,007 | 0,781 ± 0,011 |

<table>
  <tr>
    <td><img src="rapor/sekiller/kutu_fruitseg30.png" alt="FruitSeg30 IoU dağılımı"></td>
    <td><img src="rapor/sekiller/kutu_ph2.png" alt="PH2 IoU dağılımı"></td>
  </tr>
</table>

**Öne çıkan bulgular**

1. **Kuantum açılarını eğitmek fark yaratmadı.** Açıları sabit tutulan model iki veri setinde de aynı düzeyde.
2. **FruitSeg30'daki kazanç klasik bir nedenle açıklanıyor.** Kuantum içermeyen `kopya` modeli, Qu-Net ile aynı düzeyde sonuç veriyor (fark 0,0006; p = 0,77).
3. **PH²'de Qu-Net lehine bir eğilim var**, ancak istatistiksel olarak anlamlı değil (U-Net'e göre +0,031; p = 0,44).

<details>
<summary><b>Örnek tahminler (PH²)</b></summary>
<br>

![PH2 örnek tahminler](rapor/sekiller/ornek_ph2.png)

</details>

<details>
<summary><b>Sınırlamalar</b></summary>
<br>

- FruitSeg30 tek, PH² iki rastgele tohumla eğitildi. PH²'de 5 kat olduğu için küçük farklar saptanamaz.
- Her veri setinde tek Qu-Net yapılandırması denendi. ISBI-2012 ve 12 kübitlik modeller kapsam dışı.
- Devreler gürültüsüz simülatörde çalıştırıldı, gerçek kuantum donanımı kullanılmadı.

</details>

## Proje yapısı

```text
├── src/
│   ├── devre.py          kuantum devre
│   ├── modeller.py       QuFeX katmanı, U-Net, Qu-Net
│   ├── veri.py           veri okuma ve bölme
│   ├── olcutler.py       IoU hesapları
│   ├── egitim.py         eğitim ve kayıt
│   └── grafik.py         tablo ve şekiller
├── notebooklar/          Colab notebook'ları (sırayla)
├── sonuclar/             deney sonuç tabloları
├── rapor/sekiller/       şekiller
└── requirements.txt
```

## Çalıştırma

Proje Google Colab için hazırlandı, GPU gerekmez.

1. Google Drive'da `QuFex_Projesi` klasörünü oluşturun ve `src/` ile `notebooklar/` klasörlerini içine kopyalayın.
2. Notebook'ları sırayla açıp çalıştırın:

| Sıra | Notebook | İşi |
|:--:|:--|:--|
| 1 | `01_veri_indirme` | Veri setlerini Drive'a indirir |
| 2 | `02_veri_inceleme` | Görüntü ve maskeleri kontrol eder |
| 3 | `03_kuantum_devre` | Devreyi çizer ve test eder |
| 4 | `04_unet` | Klasik modeli eğitir |
| 5 | `05_qunet` | Hibrit modeli eğitir |
| 6 | `06_ablasyon` | Kontrol modellerini eğitir |
| 7 | `07_analiz` | Tablo ve şekilleri üretir |

Biten deneyler kaydedilir. Oturum koparsa kaldığı yerden devam eder.

## Veri

Veri setleri bu depoda **yer almaz**, ilk notebook tarafından yazarların depolarından indirilir.

| Veri seti | İçerik | Bağlantı |
|:--|:--|:--|
| FruitSeg30 (alt küme) | 751 meyve görüntüsü | [Qu-Net](https://github.com/Jain-Naman/Qu-Net) |
| PH² | 200 dermoskopi görüntüsü | [QuNet-Ph2](https://github.com/Jain-Naman/QuNet-Ph2) · [asıl kaynak](https://www.fc.up.pt/addi/project.html) |

## Kaynak

N. Jain, A. Kalev, *QuFeX: Quantum Feature Extraction Module for Hybrid Quantum-Classical Deep Neural Networks*, [arXiv:2501.13165](https://arxiv.org/abs/2501.13165).

Kod, yazarların MIT lisanslı TensorFlow kodu temel alınarak yazılmıştır. Bu depo yazarların resmî deposu değildir.
