"""Membuat data sintetis nonlinear (model Newton + FDM) dan menghitung ulang angka di artikel RABIT (draf v17).

Cara menjalankan:
  py buat_data_nonlinear.py
  py buat_data_nonlinear.py --keluaran Data_Sintetis_Nonlinear_Newton_FDM.xlsx

Isi skrip:
  1. Data latih linear (sama dengan data yang melatih model di aplikasi)  -> Tabel 1, 2, 4 dan uji 80/20
  2. Data nonlinear: model Newton diselesaikan dengan FDM eksplisit       -> Tabel 2 dan Persamaan (1)-(2)
  3. Uji model aplikasi dan model yang dilatih ulang pada data nonlinear  -> Tabel 7, Gambar 5, teks pembahasan
  4. Menyimpan data nonlinear (kadar air kesetimbangan 10%) ke Excel

Catatan penting:
  - Data nonlinear adalah HASIL SIMULASI, bukan pengukuran, dan TIDAK dipakai untuk melatih model di aplikasi.
  - Kadar air kesetimbangan 10% basis basah adalah ASUMSI; nilai 8% dan 12% ikut diuji.
  - Hanya membutuhkan numpy dan openpyxl:  py -m pip install numpy openpyxl
"""

import argparse

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Font

# ---------------------------------------------------------------------------
# Nilai acuan (Suhelmi dkk., 2022) dan pengaturan waktu
# ---------------------------------------------------------------------------
KADAR_AIR_AWAL = 28.0      # % basis basah
KADAR_AIR_AKHIR = 14.0     # % basis basah
SUHU_GABAH_AWAL = 26.0     # °C
SUHU_GABAH_AKHIR = 40.0    # °C
SUHU_UDARA_PENGERING = 70.0  # °C, suhu yang didekati suhu gabah pada model nonlinear
DURASI_MENIT = 1200        # 20 jam
LANGKAH_DETIK = 5
N = DURASI_MENIT * 60 // LANGKAH_DETIK + 1   # 14.401 baris
DT_MENIT = LANGKAH_DETIK / 60

# Bobot dan bias model yang terpasang di aplikasi (log pelatihan, Tabel 3)
BOBOT_APLIKASI = {"kadar_air": 0.6666613, "suhu_gabah": -0.3333384, "suhu_ruangan": 0.0000027, "suhu_pembakaran": 0.0000285}
BIAS_APLIKASI = 0.3333229

# Pengaturan pelatihan, sama dengan model.py
LEARNING_RATE = 0.01
ITERASI = 20000


# ---------------------------------------------------------------------------
# 1. Data latih linear
# ---------------------------------------------------------------------------
def buat_data_linear() -> dict[str, np.ndarray]:
    """Data latih aplikasi: kadar air dan suhu gabah berubah lurus terhadap waktu."""
    n = np.arange(N)
    s = n / (N - 1)                                   # 0 di awal, 1 di akhir
    return {
        "kadar_air": KADAR_AIR_AWAL - (KADAR_AIR_AWAL - KADAR_AIR_AKHIR) * s,
        "suhu_gabah": SUHU_GABAH_AWAL + (SUHU_GABAH_AKHIR - SUHU_GABAH_AWAL) * s,
        "suhu_ruangan": 28 + 2 * np.sin(np.deg2rad(n)),
        "suhu_pembakaran": 300 + 10 * np.sin(np.deg2rad(2 * n)) + np.random.RandomState(42).normal(0, 2, N),
        "sisa_menit": DURASI_MENIT * (1 - s),
    }


# ---------------------------------------------------------------------------
# 2. Data nonlinear: model Newton, diselesaikan dengan FDM eksplisit
# ---------------------------------------------------------------------------
def basis_kering(persen_basah: float) -> float:
    """Ubah kadar air basis basah (%) menjadi basis kering (kg air / kg bahan kering)."""
    return persen_basah / (100 - persen_basah)


def basis_basah(x: np.ndarray) -> np.ndarray:
    """Ubah kadar air basis kering menjadi basis basah (%)."""
    return 100 * x / (1 + x)


def kalibrasi(awal: float, akhir: float, tujuan: float) -> float:
    """Cari konstanta laju (per menit) agar FDM tepat berakhir di nilai 'akhir' setelah N-1 langkah."""
    rasio_per_langkah = ((akhir - tujuan) / (awal - tujuan)) ** (1 / (N - 1))
    return (1 - rasio_per_langkah) / DT_MENIT


def kadar_air_newton(kadar_air_setimbang: float) -> tuple[np.ndarray, float]:
    """Persamaan (1): X[i] = X[i-1] - k (X[i-1] - Xe) dt, dengan X basis kering."""
    x0, xf, xe = basis_kering(KADAR_AIR_AWAL), basis_kering(KADAR_AIR_AKHIR), basis_kering(kadar_air_setimbang)
    k = kalibrasi(x0, xf, xe)
    x = np.empty(N)
    x[0] = x0
    for i in range(1, N):
        x[i] = x[i - 1] - k * (x[i - 1] - xe) * DT_MENIT
    return basis_basah(x), k


def suhu_gabah_newton() -> tuple[np.ndarray, float]:
    """Persamaan (2): T[i] = T[i-1] + h (70 - T[i-1]) dt."""
    h = kalibrasi(SUHU_GABAH_AWAL, SUHU_GABAH_AKHIR, SUHU_UDARA_PENGERING)
    t = np.empty(N)
    t[0] = SUHU_GABAH_AWAL
    for i in range(1, N):
        t[i] = t[i - 1] + h * (SUHU_UDARA_PENGERING - t[i - 1]) * DT_MENIT
    return t, h


def buat_data_nonlinear(kadar_air_setimbang: float) -> tuple[dict[str, np.ndarray], float, float]:
    kadar_air, k = kadar_air_newton(kadar_air_setimbang)
    suhu, h = suhu_gabah_newton()
    acak = np.random.RandomState(42)                  # urutan pemanggilan tetap: ruangan dulu, lalu pembakaran
    data = {
        "kadar_air": kadar_air,
        "suhu_gabah": suhu,
        "suhu_ruangan": acak.normal(30, 0.5, N),
        "suhu_pembakaran": acak.normal(300, 2, N),
        "sisa_menit": DURASI_MENIT - np.arange(N) * DT_MENIT,
    }
    return data, k, h


# ---------------------------------------------------------------------------
# 3. Model: estimasi model aplikasi, pelatihan ulang, dan metrik
# ---------------------------------------------------------------------------
FITUR = ["kadar_air", "suhu_gabah", "suhu_ruangan", "suhu_pembakaran"]


def matriks(data: dict[str, np.ndarray]) -> np.ndarray:
    return np.column_stack([data[f] for f in FITUR])


def estimasi_aplikasi(data: dict[str, np.ndarray], batas: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Model yang terpasang di aplikasi. Normalisasi memakai batas min-max data latih linear."""
    lo, hi = batas
    x = (matriks(data) - lo) / (hi - lo)
    w = np.array([BOBOT_APLIKASI[f] for f in FITUR])
    return DURASI_MENIT * (x @ w + BIAS_APLIKASI)


def latih(data: dict[str, np.ndarray], baris: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, float]:
    """Gradient descent seperti model.py: normalisasi min-max, bobot awal nol, lr 0,01, 20.000 iterasi."""
    f = matriks(data)
    lo, hi = f[baris].min(0), f[baris].max(0)
    x = (f[baris] - lo) / (hi - lo)
    y_maks = data["sisa_menit"][baris].max()
    y = data["sisa_menit"][baris] / y_maks
    m = len(y)
    xtx, xm, xty, ym = x.T @ x / m, x.mean(0), x.T @ y / m, y.mean()
    w, b = np.zeros(len(FITUR)), 0.0
    for _ in range(ITERASI + 1):                      # model.py juga melakukan satu langkah di iterasi ke-0
        grad_w = xtx @ w + xm * b - xty
        grad_b = xm @ w + b - ym
        w -= LEARNING_RATE * grad_w
        b -= LEARNING_RATE * grad_b
    return w, b, lo, hi, y_maks


def prediksi(data: dict[str, np.ndarray], model: tuple) -> np.ndarray:
    w, b, lo, hi, y_maks = model
    return y_maks * (((matriks(data) - lo) / (hi - lo)) @ w + b)


def metrik(perkiraan: np.ndarray, aktual: np.ndarray) -> dict[str, float]:
    galat = perkiraan - aktual
    return {
        "RMSE": float(np.sqrt((galat ** 2).mean())),
        "MAE": float(np.abs(galat).mean()),
        "galat_maks": float(np.abs(galat).max()),
        "R2": float(1 - (galat ** 2).sum() / ((aktual - aktual.mean()) ** 2).sum()),
    }


def cetak(label: str, m: dict[str, float]) -> None:
    print(f"  {label:<45} RMSE {m['RMSE']:9.4f} | MAE {m['MAE']:8.2f} | maks {m['galat_maks']:8.2f} | R² {m['R2']:.4f}")


# ---------------------------------------------------------------------------
# 4. Simpan ke Excel
# ---------------------------------------------------------------------------
def simpan_excel(path: str, data: dict[str, np.ndarray], k: float, h: float) -> None:
    massa = 20000 * (1 - KADAR_AIR_AWAL / 100) / (1 - data["kadar_air"] / 100)   # massa bahan kering tetap
    wb = Workbook()
    wb.remove(wb.worksheets[0])                       # hapus lembar kosong bawaan
    ket = wb.create_sheet("Keterangan")
    for baris in [
        ["Data sintetis NONLINEAR (simulasi, bukan pengukuran, tidak dipakai melatih model di aplikasi)"],
        [],
        ["Nilai acuan", "Suhelmi dkk. (2022): 28 ke 14%, 26 ke 40 °C, udara pengering 70 °C, 20 ton, 1.200 menit"],
        ["Kadar air", "Model Newton dengan FDM eksplisit: X[i] = X[i-1] - k (X[i-1] - Xe) dt, X basis kering"],
        ["Suhu gabah", "T[i] = T[i-1] + h (70 - T[i-1]) dt"],
        ["k (per menit)", round(k, 7)],
        ["h (per menit)", round(h, 8)],
        ["Kalibrasi", "k dan h dipilih agar nilai akhir tepat 14% dan 40 °C setelah 1.200 menit"],
        ["ASUMSI", "Kadar air kesetimbangan 10% basis basah (tidak ada di jurnal acuan)"],
        ["Suhu ruangan dan pembakaran", "Acak normal 30 ± 0,5 °C dan 300 ± 2 °C, seed 42"],
        ["Massa gabah", "20.000 x (1 - 0,28) / (1 - kadar air), massa bahan kering tetap"],
    ]:
        ket.append(baris)
    ket["A1"].font = Font(bold=True)
    ket.column_dimensions["A"].width = 30
    ket.column_dimensions["B"].width = 100

    lembar = wb.create_sheet("Data")
    lembar.append(["Interval (detik)", "Estimasi (menit)", "Kadar Air Gabah (%)", "Suhu Gabah (°C)", "Suhu Ruangan (°C)", "Suhu Pembakaran (°C)", "Massa Gabah (Kg)"])
    for i in range(N):
        lembar.append([i * LANGKAH_DETIK] + [round(float(v), 6) for v in (
            data["sisa_menit"][i], data["kadar_air"][i], data["suhu_gabah"][i],
            data["suhu_ruangan"][i], data["suhu_pembakaran"][i], massa[i])])
    for sel in lembar[1]:
        sel.font = Font(bold=True)
    lembar.freeze_panes = "A2"
    wb.save(path)


# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--keluaran", default="Data_Sintetis_Nonlinear_Newton_FDM.xlsx")
    args = p.parse_args()

    semua = np.arange(N)
    linear = buat_data_linear()
    batas_latih = (matriks(linear).min(0), matriks(linear).max(0))

    print("=== 1. Data latih linear (Tabel 4 dan uji 80/20) ===")
    model_linear = latih(linear, semua)
    print("  Bobot hasil pelatihan ulang:", np.round(model_linear[0], 7), "bias", round(model_linear[1], 7))
    cetak("Model aplikasi pada data linear", metrik(estimasi_aplikasi(linear, batas_latih), linear["sisa_menit"]))
    acak = np.random.RandomState(1).permutation(N)
    batas = int(0.8 * N)
    model_8020 = latih(linear, acak[:batas])
    cetak("Acak 80/20 pada data linear (data uji)", metrik(prediksi(linear, model_8020)[acak[batas:]], linear["sisa_menit"][acak[batas:]]))

    print("\n=== 2. Data nonlinear (kadar air kesetimbangan 10%) ===")
    data10, k, h = buat_data_nonlinear(10)
    print(f"  k = {k:.7f} per menit, h = {h:.8f} per menit")
    print("  Tabel 2 (jam, sisa menit, kadar air linear, suhu linear, kadar air FDM, suhu FDM):")
    for jam in (0, 5, 10, 15, 20):
        i = jam * 720
        print(f"    {jam:>2} | {linear['sisa_menit'][i]:7.0f} | {linear['kadar_air'][i]:5.2f} | {linear['suhu_gabah'][i]:5.2f}" f" | {data10['kadar_air'][i]:5.2f} | {data10['suhu_gabah'][i]:5.2f}")

    print("\n=== 3. Tabel 7 dan pembahasan ===")
    for me in (10, 8, 12):
        data, _, _ = buat_data_nonlinear(me)
        app = estimasi_aplikasi(data, batas_latih)
        ulang = latih(data, semua)
        print(f" Kadar air kesetimbangan {me}%:")
        cetak("Model aplikasi pada data nonlinear", metrik(app, data["sisa_menit"]))
        cetak("Model dilatih ulang pada data nonlinear", metrik(prediksi(data, ulang), data["sisa_menit"]))
        if me == 10:
            i10 = 10 * 720
            print(f"  Pada jam ke-10: sisa sebenarnya {data['sisa_menit'][i10]:.0f} menit, model aplikasi {app[i10]:.0f} menit")
            print(f"  Model dilatih ulang saat kadar air 14%: {prediksi(data, ulang)[-1]:.0f} menit")
            print("  Bobot model dilatih ulang:", np.round(ulang[0], 4), "bias", round(ulang[1], 4))

    simpan_excel(args.keluaran, data10, k, h)
    print("\nData nonlinear (kadar air kesetimbangan 10%) tersimpan di", args.keluaran)


if __name__ == "__main__":
    main()