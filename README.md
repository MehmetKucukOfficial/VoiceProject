# VoiceProject 🎙️

Türkçe konuşmayı yazıya döken ve sesin kime ait olduğunu tahmin eden bir masaüstü uygulaması. MFCC öznitelikleri ve SVM sınıflandırıcısıyla konuşmacı tanıma yapar, Google Speech Recognition ile Türkçe metne çevirir.

## Özellikler

- **Konuşmacı tanıma:** Ses kayıtlarından 13 boyutlu MFCC öznitelikleri çıkarılır, doğrusal çekirdekli SVM ile konuşmacı sınıflandırılır.
- **Konuşmadan metne:** Ses Türkçe (`tr-TR`) olarak yazıya dökülür.
- **Kelime sayımı:** Tanınan metindeki kelime sayısı gösterilir.
- **Canlı kayıt:** Mikrofondan 5 saniyelik kayıt alıp doğrudan analiz eder.
- **Görselleştirme:** Sesin kroma özelliği histogramı arayüzde çizilir.
- **Değerlendirme:** Tahminler için doğruluk (accuracy) ve F1 skoru hesaplanır.
- **Format desteği:** MP3 gibi dosyalar FFmpeg ile otomatik olarak WAV'a çevrilir.

## Nasıl çalışır?

```
Ses dosyası / mikrofon
        │
        ├──► librosa ──► MFCC (13) ──► SVM ──► Konuşmacı
        │
        ├──► SpeechRecognition (tr-TR) ──► Metin ──► Kelime sayısı
        │
        └──► Kroma histogramı ──► Tkinter arayüzü
```

## Teknolojiler

| Alan | Kütüphane |
|---|---|
| Ses işleme | librosa, pydub, PyAudio |
| Makine öğrenmesi | scikit-learn (SVC, LabelEncoder, metrikler) |
| Konuşma tanıma | SpeechRecognition (Google Web Speech API) |
| Arayüz | Tkinter, Matplotlib |
| Paketleme | PyInstaller (`main.spec`) |

## Kurulum

```bash
pip install librosa numpy matplotlib SpeechRecognition pydub scikit-learn pyaudio
```

- [FFmpeg](https://ffmpeg.org) kurulu olmalıdır. Kod varsayılan olarak `C:\ffmpeg\bin\ffmpeg.exe` yolunu kullanır; farklıysa `main.py` içindeki `AudioSegment.converter` satırını güncelleyin.
- Konuşma tanıma için internet bağlantısı gerekir.

## Kullanım

1. Her konuşmacı için bir eğitim kaydını `audio_files/` klasörüne koyun ve `main.py` içindeki `audio_files` ve `labels` listelerini güncelleyin. (Kişisel ses verisi olduğu için eğitim kayıtları depoya eklenmemiştir.)
2. Uygulamayı başlatın:
   ```bash
   python main.py
   ```
3. Bir ses dosyası seçin ya da canlı kayıt alın; konuşmacı tahmini, metin, kelime sayısı ve histogram ekranda görünür.

Windows için tek dosyalık çalıştırılabilir oluşturmak:
```bash
pyinstaller main.spec
```
