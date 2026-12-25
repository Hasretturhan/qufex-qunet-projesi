\# QuFeX / Qu-Net: yeniden uygulama ve ablasyon çalışması



Kuantum özellik çıkarım modülü QuFeX'in U-Net darboğazına yerleştirildiği hibrit Qu-Net modelinin PyTorch ve PennyLane ile yeniden uygulanması. Kuantum katmanın katkısını sınamak için ek kontrol modelleri eğitilmiştir.



\## Sonuçlar (test IoU, 0,5 eşik, ortalama ± std)



| Darboğaz | FruitSeg30 (10 bölme) | PH² (5 kat, 2 tohum) |

|---|---|---|

| Klasik evrişim (U-Net) | 0,909 ± 0,013 | 0,750 ± 0,045 |

| Boş | 0,902 ± 0,004 | 0,770 ± 0,029 |

| Kopya (kuantumsuz, çift kanal) | 0,908 ± 0,007 | - |

| QuFeX, açılar sabit | 0,911 ± 0,007 | 0,784 ± 0,007 |

| QuFeX, açılar eğitiliyor (Qu-Net) | 0,909 ± 0,007 | 0,781 ± 0,011 |



İncelenen ayarlarda kuantum açılarını eğitmenin ölçülebilir bir katkısı saptanmamıştır.



!\[FruitSeg30](rapor/sekiller/kutu\_fruitseg30.png)

!\[PH2](rapor/sekiller/kutu\_ph2.png)



\## Klasörler



\- `src/`: devre, modeller, veri okuma, eğitim, ölçütler ve grafikler

\- `notebooklar/`: sırayla çalıştırılan Colab notebook'ları

\- `sonuclar/`: deney sonuç tabloları

\- `rapor/sekiller/`: şekiller



\## Çalıştırma



Google Drive'da `QuFex\_Projesi` klasörünü oluşturup `src/` klasörünü içine kopyalayın ve notebook'ları Colab'da sırayla çalıştırın. GPU gerekmez.



\## Veri



Veri setleri bu depoda yoktur, `01\_veri\_indirme.ipynb` yazarların depolarından indirir: \[FruitSeg30](https://github.com/Jain-Naman/Qu-Net), \[PH²](https://github.com/Jain-Naman/QuNet-Ph2), \[ISBI-2012](https://github.com/Jain-Naman/QuNet-ISBI). PH²'nin asıl kaynağı \[ADDI projesidir](https://www.fc.up.pt/addi/project.html).



\## Kaynak



N. Jain, A. Kalev, \*QuFeX: Quantum Feature Extraction Module for Hybrid Quantum-Classical Deep Neural Networks\*, \[arXiv:2501.13165](https://arxiv.org/abs/2501.13165). Kod, yazarların MIT lisanslı TensorFlow kodu temel alınarak yazılmıştır.

