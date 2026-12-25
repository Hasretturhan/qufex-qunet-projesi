"""QuFeX kuantum devresi (arXiv:2501.13165)."""
import math

import pennylane as qml


def _blok(kapi_a, kapi_b, aci, a, b):
    """U bloğu: iki tek-kübit dönüşü + CNOT."""
    kapi_a(aci[0], wires=a)
    kapi_b(aci[1], wires=b)
    qml.CNOT(wires=[a, b])


def _katman(kapi_a, kapi_b, aci, tel):
    """U'yu komşu çiftlere (önce çift, sonra tek konumlar), ardından V=CZ uygula."""
    ciftler = [(tel[i], tel[i + 1]) for i in range(0, len(tel) - 1, 2)]
    aralar = [(tel[i], tel[i + 1]) for i in range(1, len(tel) - 1, 2)]
    for a, b in ciftler + aralar:
        _blok(kapi_a, kapi_b, aci, a, b)
    for a, b in ciftler:
        qml.CZ(wires=[a, b])


def qufex_devresi(n_kubit, filtre=1):
    """filtre=1: RY kodlama, Z ölçümü.  filtre=2: H + RZ kodlama, X ölçümü."""
    dev = qml.device("default.qubit", wires=n_kubit)
    teller = list(range(n_kubit))
    # 2. katman çift numaralı kübitlerde çalışır; n=6 gibi durumlarda tek kalan
    # son kübit, yazarların kodundaki gibi U2'ye girmez.
    ust = teller[::2]
    ust = ust[: len(ust) // 2 * 2]

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def devre(inputs, w0, w1):
        if filtre == 1:
            qml.AngleEmbedding(inputs * math.pi, wires=teller, rotation="Y")
            _katman(qml.RX, qml.RZ, w0, teller)   # U1, V1
            _katman(qml.RX, qml.RY, w1, ust)      # U2, V2
            olcum = qml.PauliZ
        else:
            for t in teller:
                qml.Hadamard(wires=t)
            qml.AngleEmbedding(inputs * math.pi, wires=teller, rotation="Z")
            _katman(qml.RY, qml.RX, w0, teller)
            _katman(qml.RZ, qml.RX, w1, ust)
            olcum = qml.PauliX
        return [qml.expval(olcum(t)) for t in teller]

    return devre
