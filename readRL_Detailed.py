import numpy as np
import mne
import matplotlib.pyplot as plt

# --- VERİ YÜKLEME ---
file_address = mne.datasets.eegbci.load_data(subjects=1, runs=[3,7,11])
raw_motor = mne.io.read_raw_edf(file_address[0], preload=True)

# MNE, birden fazla dosyayı okuyup birleştirmek için şu yöntemi kullanır:
raws = [mne.io.read_raw_edf(f, preload=True) for f in file_address]
raw_motor = mne.concatenate_raws(raws)

# Mu ritmi için filtrele
raw_motor.filter(8., 12., fir_design='firwin')
raw_motor.set_eeg_reference('average', projection=False)

events, event_id = mne.events_from_annotations(raw_motor)
event_id = {'Dinlenme': 1, 'Sol_Yumruk': 2, 'Sag_Yumruk': 3}

epochs = mne.Epochs(raw_motor, events, event_id=event_id,
                    tmin=-1, tmax=4,
                    baseline=(-1, 0),
                    preload=True)

# Kanal ismi düzeltmeleri
epochs.rename_channels(lambda x: x.strip('.').upper())
isim_duzeltme = {
    'FCZ': 'FCz', 'CZ': 'Cz', 'CPZ': 'CPz',
    'FP1': 'Fp1', 'FPZ': 'Fpz', 'FP2': 'Fp2',
    'AFZ': 'AFz', 'FZ': 'Fz', 'PZ': 'Pz',
    'POZ': 'POz', 'OZ': 'Oz', 'IZ': 'Iz'
}
mevcut = epochs.info['ch_names']
yapilacak = {k: v for k, v in isim_duzeltme.items() if k in mevcut}
epochs.rename_channels(yapilacak)
montage = mne.channels.make_standard_montage('standard_1020')
epochs.set_montage(montage)

# --- GÜÇ HESABI ---
sol_data = epochs['Sol_Yumruk'].get_data()
sag_data = epochs['Sag_Yumruk'].get_data()
din_data = epochs['Dinlenme'].get_data()

sol_power = (sol_data ** 2).mean(axis=2).mean(axis=0)
sag_power = (sag_data ** 2).mean(axis=2).mean(axis=0)
din_power = (din_data ** 2).mean(axis=2).mean(axis=0)

# ERD: negatif = baskılanma (motor korteks çalışıyor demek)
sol_erd = (sol_power - din_power) / (din_power + 1e-10)
sag_erd = (sag_power - din_power) / (din_power + 1e-10)

# --- GÖRSEL ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
fig.suptitle('Motor İmgeleme EEG Analizi (8-12 Hz Mu Ritmi)', fontsize=14, fontweight='bold')

# Sınır değeri: her iki harita aynı skala kullanırsa karşılaştırma kolaylaşır
vlim = max(abs(sol_erd).max(), abs(sag_erd).max())

# --- Harita 1: Sol Yumruk ERD ---
im1, _ = mne.viz.plot_topomap(
    sol_erd, epochs.info,
    axes=axes[0],
    cmap='RdBu_r',    # Kırmızı = artan güç, Mavi = azalan güç (baskılanma)
    vlim=(-vlim, vlim),
    show=False
)
axes[0].set_title('SOL YUMRUK\n(Beklenti: Sağ taraf=mavi)', fontsize=11)

# --- Harita 2: Sağ Yumruk ERD ---
im2, _ = mne.viz.plot_topomap(
    sag_erd, epochs.info,
    axes=axes[1],
    cmap='RdBu_r',
    vlim=(-vlim, vlim),
    show=False
)
axes[1].set_title('SAĞ YUMRUK\n(Beklenti: Sol taraf=mavi)', fontsize=11)

# --- Harita 3: Sol - Sağ Farkı (Lateralizasyon) ---
fark = sol_erd - sag_erd
vlim_fark = abs(fark).max()

im3, _ = mne.viz.plot_topomap(
    fark, epochs.info,
    axes=axes[2],
    cmap='RdBu_r',
    vlim=(-vlim_fark, vlim_fark),
    show=False
)
axes[2].set_title('SOL - SAĞ FARKI\n(Kırmızı=Sol baskın, Mavi=Sağ baskın)', fontsize=11)

# Renk çubuğu ekle
plt.colorbar(im1, ax=axes[0], label='ERD (negatif=baskılanma)')
plt.colorbar(im2, ax=axes[1], label='ERD (negatif=baskılanma)')
plt.colorbar(im3, ax=axes[2], label='Sol - Sağ farkı')

# Açıklama kutusu
fig.text(0.5, 0.01,
         'MAVİ = Mu ritmi azaldı = O bölge ÇALIŞIYOR  |  KIRMIZI = Mu ritmi arttı = O bölge sakin',
         ha='center', fontsize=10, style='italic',
         bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

plt.tight_layout(rect=[0, 0.05, 1, 1])
plt.show()

# --- SAYISAL KONTROL ---
c3_idx = epochs.ch_names.index('C3')
c4_idx = epochs.ch_names.index('C4')

print("\n╔══════════════════════════════════════════════╗")
print("║         C3 ve C4 ERD Değerleri               ║")
print("╠══════════════════════════════════════════════╣")
print(f"║ Sol Yumruk → C3: {sol_erd[c3_idx]:+.3f}  |  C4: {sol_erd[c4_idx]:+.3f}  ║")
print(f"║ Sağ Yumruk → C3: {sag_erd[c3_idx]:+.3f}  |  C4: {sag_erd[c4_idx]:+.3f}  ║")
print("╠══════════════════════════════════════════════╣")
print("║ BEKLENEN:                                    ║")
print("║  Sol Yumruk → C4 daha negatif olmalı        ║")
print("║  Sağ Yumruk → C3 daha negatif olmalı        ║")
print("╚══════════════════════════════════════════════╝")

"""

## Renkleri Okuma Rehberi
```
RdBu_r renk haritasında:

KIRMIZI (+) → Mu gücü ARTTI → Beyin sakin, dinleniyor
MAVİ   (-) → Mu gücü AZALDI → Beyin ÇALIŞIYOR (ERD)

Sol Yumruk haritasında görmek istediğin:
┌─────────────────────────┐
│  Kırmızı  │   MAVİ     │
│ (sol taraf│ (sağ taraf │
│  sakin)   │  çalışıyor)│
└─────────────────────────┘

Sağ Yumruk haritasında görmek istediğin:
┌─────────────────────────┐
│   MAVİ    │  Kırmızı   │
│ (sol taraf│ (sağ taraf │
│ çalışıyor)│  sakin)    │
└─────────────────────────┘
"""