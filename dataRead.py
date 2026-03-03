import mne 
#bu mne verinin kendisi değil; veriyi okumayı, temizlemeyi, çizmeyi bilen bir python kodları(fonksiyonları) bulunduran bir kütüphane
import matplotlib.pyplot as plt

file_adress=mne.datasets.eegbci.load_data(subjects=1, runs=[2])
#python'da "." bunun içindeki demek 
#MNE" kütüphanesine gir -> "datasets" klasörünü aç -> "eegbci" dosyasını bul -> Onun içindeki "load_data" fonksiyonunu ÇALIŞTIR. Ama çalıştırırken şu ayarları kullan: Konu (Subject) 1 olsun, Tur (Run) 1. tur olsun.
#Veritabanına git. 1 numaralı adamın(subjecs), koltukta gözleri açık boş boş oturduğu anın (Run 1) kaydını bana getir.

print(file_adress[0])#ilk dosyanın yolunu yapıştırıyor
#şimdi istediğimiz verinin bulunduğu dosya internetten indirildi ve şu an diskte(kalıcı,silinemez)
#bizim bu dosyanın içindeki verileri okumamız lazım, hızlıca yapmak için önce diskten RAM'e yazmalıyız, böylece işlemci disk yerine veriyi RAM den alır, hızlı olur

raw=mne.io.read_raw_edf(file_adress[0],preload=True)
#mne.io paketi, bu garip dosyaları alıp Python'un anlayacağı dile çeviren bölümdür.
#raw"? MNE kütüphanesinde işlenmemiş, filtrelenmemiş, ham sinyal verisine standart olarak Raw (Ham) nesnesi denir.
#mne.io.read_raw_edf()=>Bu fonksiyon, o 0 ve 1 yığınını alır, "Ha burası 1. kanalın voltajı, şurası zaman bilgisi" diye tek tek ayıklar (Parse eder).
#[0]: "Listenin kutusunu aç, içindeki 1. elemanı (adresi) bana ver" demektir. Kutuyla değil, içindekiyle işlem yapıyoruz.
#True: "Dosyadaki (Hard Disk) verinin tamamını kopyala ve Bilgisayarın Hafızasına (RAM) yapıştır."
#False Olsaydı: Veriyi RAM'e almazdı. Biz grafiği çizdirirken her saniye diske gidip okumaya çalışırdı (Çok yavaş olurdu).
#Ey Python! MNE kütüphanesindeki EDF okuyucuyu çağır (read_raw_edf). Sonra sana verdiğim listedeki ilk dosyanın adresine git (dosya_adresleri[0]). O dosyayı aç, içindeki tüm veriyi söküp RAM'e yükle (preload=True). Ve oluşan bu yeni veri nesnesinin adını da raw koy (raw =).

#raw.plot(duration=5,n_channels=10, block=True)
# duration=5  -> Sadece ilk 5 saniyeyi göster (yoksa hepsini sığdırmaya çalışır)
# n_channels=10 -> Sadece ilk 10 sensörü göster (ekran dolsun istemiyoruz)
#row nesnesinde binlerce voltaj değeri tutuluyor o yüzden insan algılayışı için bu değerleri bir grafiğe dökmek lazım ki veriyi analiz edebilelim o yüden plot() fonksiyonunu kullanıyoruz
#bu grafikte voltaj değerlerinden bir yorum yapamıyoruz, Hz'e dönüştürmemiz lazım?
#bu grafikte time domain bunu frequency domainine çevireceğiz
# Gözler Açık/Rahat: Beyin 10 Hz (Saniyede 10 vuruş) ritminde "Bass" vurur. (Buna Alfa Dalgası denir).
#Düşünme/Hareket: Beyin hızlanır, 20-30 Hz ritmine çıkar.

# Adım A: Önce şu gıcık noktalardan (.) kurtulalım ve hepsini büyük yapalım
# Örnek: 'Fc5.' -> 'FC5' olur. (Bu çoğu kanal için doğrudur)
raw.rename_channels(lambda x: x.strip('.').upper())

# Adım B: Ama 'CZ', 'FZ' gibi kanalları MNE kabul etmez. 'Cz', 'Fz' ister.
# Bu yüzden onları özel bir sözlükle düzeltiyoruz.
isim_duzeltme = {
    'FCZ': 'FCz', 'CZ': 'Cz', 'CPZ': 'CPz',
    'FP1': 'Fp1', 'FPZ': 'Fpz', 'FP2': 'Fp2',
    'AFZ': 'AFz', 'FZ': 'Fz', 'PZ': 'Pz',
    'POZ': 'POz', 'OZ': 'Oz', 'IZ': 'Iz'
}

# Verimizde sadece var olanları değiştirelim (Hata almamak için)
mevcut_kanallar = raw.info['ch_names']
yapilacak_degisiklikler = {k: v for k, v in isim_duzeltme.items() if k in mevcut_kanallar}

raw.rename_channels(yapilacak_degisiklikler)
# Sorun: Verimizde sensör isimleri (C3, C4) var ama koordinatları (X, Y, Z) yok.
# Çözüm: "Standard 10-20" denilen dünya standardı kafa haritasını oluşturuyoruz.
# Bu harita, C3'ün kafanın neresinde olduğunu bilir.
montage = mne.channels.make_standard_montage('standard_1020')

# Oluşturduğumuz bu haritayı, ham verimize (raw) yapıştırıyoruz.
# Artık bilgisayar hangi sinyalin beynin neresinden geldiğini biliyor!
# (Bunu yapmazsak "RuntimeWarning: Channel locations not available" uyarısı alırız).
raw.set_montage(montage)

raw.compute_psd(fmax=30).plot()
plt.show()
# compute_psd() -> Sinyali parçalarına ayır (Fourier Dönüşümü yap)
# fmax=50 -> Sadece 0 ile 50 Hz arasını göster (Beyin genelde bu aralıktadır)
#X Ekseni (Yatay): Artık saniye değil, FREKANS (Hz) olacak. (0, 10, 20, 30...)
#Y Ekseni (Dikey): O frekansın GÜCÜ (Power).

# Raw verisinin zaman bilgilerini al
toplam_saniye = raw.times[-1]  # Son zaman noktası

# --- KAFA HARİTASI (TOPOMAP) ÇİZİMİ ---
print("Kafa Haritası (Topomap) çiziliyor...")

# plot_psd_topomap: "Hangi frekansta, beynin neresi aktif?" haritası.
# bands=[(8, 12, 'Alfa')]: "Bana sadece 8-12 Hz arasındaki (Alfa) gücü göster" diyoruz.
# cmap='RdBu_r': Kırmızı-Mavi renk skalası kullan (Kırmızı=Yüksek Güç).
raw.compute_psd(fmax=30).plot_topomap(bands=[(8, 12, 'Alfa')], cmap='RdBu_r')

print("Epochs kutusunun kanal isimleri:")
print(epochs.info['ch_names'][:5]) # İlk 5 tanesini göster

plt.show()
#Bu kırmızılık, "Gözler kapalı, Görme Merkezi (Arka taraf) dinleniyor" demektir. Arka tarafta osilasyon yüksek.

