import mne
import matplotlib.pyplot as plt

file_address=mne.datasets.eegbci.load_data(subjects=10, runs=[3])

raw_motor=mne.io.read_raw_edf(file_address[0],preload=True)

raw_motor.plot(duration=5, n_channels=10, block=True)

# Dosyanın içindeki olayları (Events) bul ve ekrana yaz
print("Olaylar çözümleniyor...")

# events_from_annotations: "Git o renkli kutuların ne anlama geldiğini oku" der.
events, event_id = mne.events_from_annotations(raw_motor)

print("\n--- İŞTE BULDUĞUMUZ ETİKETLER ---")
print(event_id)
print("---------------------------------")
"""
Kod (Event ID),Etiket (Label),  Anlamı (Gerçek Hayat)
1,T0,          🛌 Dinlenm       (Rest): Adam hiçbir şey yapmıyor.
2,T1,          🥊 SOL Yumruk    (Left Fist): Sol elini sıkıyor (veya hayal ediyor).
3,T2,          🥊 SAĞ Yumruk    (Right Fist): Sağ elini sıkıyor.
"""

# --- ADIM 1: KESİM İŞLEMİ (EPOCHING) ---
print("Makaslar bileniyor... Veri dilimleniyor...")

# Önce olayları (Events) tekrar garantileyelim
events, _ = mne.events_from_annotations(raw_motor)

# Olaylara TÜRKÇE isimler verelim (Grafikte güzel görünsün)
# T0=1 (Dinlenme), T1=2 (Sol), T2=3 (Sağ) olduğunu öğrenmiştik.
event_id = {'Dinlenme': 1, 'Sol_Yumruk': 2, 'Sag_Yumruk': 3}

print("\nUzamsal Filtre (CAR) uygulanıyor... Gürültü siliniyor!")
raw_motor.set_eeg_reference('average', projection=False)


# ŞİMDİ KESİYORUZ!
# tmin=-1 -> Olaydan 1 saniye öncesinden başla
# tmax=4  -> Olaydan 4 saniye sonrasına kadar git
# baseline=None -> Şimdilik düzeltme yapma (Sonra konuşacağız)
epochs = mne.Epochs(raw_motor, events, event_id=event_id, 
                    tmin=-1, tmax=4, 
                    baseline=(-1, 0), preload=True)

# --- ADIM 2: KONTROL ---
print("\n--- KESİM SONUCU ---")
print(epochs)

# --- ACİL TEMİZLİK OPERASYONU ---
print("Epochs içindeki kirli isimler temizleniyor...")

# 1. Adım: Noktaları (.) sil ve hepsini BÜYÜK HARF yap
# Örnek: 'Fc5.' -> 'FC5' olur.
epochs.rename_channels(lambda x: x.strip('.').upper()) 

# 2. Adım: Şu gıcık 'Z' harflerini düzelt (MNE standardı: Cz, Fz...)
isim_duzeltme = {
    'FCZ': 'FCz', 'CZ': 'Cz', 'CPZ': 'CPz',
    'FP1': 'Fp1', 'FPZ': 'Fpz', 'FP2': 'Fp2',
    'AFZ': 'AFz', 'FZ': 'Fz', 'PZ': 'Pz',
    'POZ': 'POz', 'OZ': 'Oz', 'IZ': 'Iz'
}

# Sadece var olanları değiştirelim (Hata almamak için filtreliyoruz)
mevcut_kanallar = epochs.info['ch_names']
yapilacaklar = {k: v for k, v in isim_duzeltme.items() if k in mevcut_kanallar}

epochs.rename_channels(yapilacaklar)


# 3. Adım: Haritayı (Montage) Çak! 🗺️
# İsimler düzeldiği için artık harita oturacak.
montage = mne.channels.make_standard_montage('standard_1020')
epochs.set_montage(montage)


#-----------------------------------------------------------------------------------------

# pick=['C3', 'C4'] -> Sadece motor korteks (el kontrol merkezi) kanallarını al
# .plot_psd() -> Frekans grafiğini çiz
# average=False -> Tüm denemeleri tek tek göster (görmesi daha kolay olur)

epochs['Sol_Yumruk'].compute_psd(picks=['C3', 'C4'], fmax=30).plot(average=True)
epochs['Sag_Yumruk'].compute_psd(picks=['C3', 'C4'], fmax=30).plot(average=True)

# 5.2 - GÖRSEL ŞÖLEN: KAFA HARİTALARI (TOPOMAP)
# Sol el hareket edince Sağ Beyin (C4) aktifleşir mi?
epochs['Sol_Yumruk'].compute_psd(fmax=30).plot_topomap(bands=[(8, 12, 'Sol Yumruk (8-12Hz)')], cmap='RdBu_r')

# Sağ el hareket edince Sol Beyin (C3) aktifleşir mi?
epochs['Sag_Yumruk'].compute_psd(fmax=30).plot_topomap(bands=[(8, 12, 'Sag Yumruk (8-12Hz)')], cmap='RdBu_r')

plt.show()


