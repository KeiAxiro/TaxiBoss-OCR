# TaxiBoss Autopilot Pipeline

Satu file yang kamu jalankan:

```powershell
.\.venv\Scripts\python.exe taxiboss.py <command>
```

Struktur `dataset/` tidak diubah. Dataset lama tetap dipakai: setiap session berisi `driving_log.csv`, folder `images/`, metadata, dan optional `session_cache.json`.

## Struktur File

- `taxiboss.py` - CLI utama untuk collect, OCR cache, reset cache, training, export, inference, audit, dan debug ROI.
- `config.py` - koordinat ROI, warna OCR, path default, threshold, dan setting training/inference.
- `vision_utils.py` - crop, mask main view/minimap, OCR speedometer warna `#FF636A`, normalisasi tensor, label cleanup.
- `dataset_loader.py` - baca session dataset, resolve image path, load speed cache, split train/validation.
- `model.py` - arsitektur model PyTorch.
- `tests/` - test detail untuk OCR, crop ROI, precompute, reset cache, dataset, model, export, dan CLI.
- `requirements.txt` - dependency project.

## Alur Normal

```powershell
.\.venv\Scripts\python.exe taxiboss.py collect --monitor 1
.\.venv\Scripts\python.exe taxiboss.py precompute-ocr
.\.venv\Scripts\python.exe taxiboss.py audit
.\.venv\Scripts\python.exe taxiboss.py train
.\.venv\Scripts\python.exe taxiboss.py export
.\.venv\Scripts\python.exe taxiboss.py infer --monitor 1
```

Lihat bantuan utama:

```powershell
.\.venv\Scripts\python.exe taxiboss.py --help
```

Lihat bantuan per command:

```powershell
.\.venv\Scripts\python.exe taxiboss.py debug-roi --help
```

## Manual Command

### `collect`

Merekam screenshot penuh dan label tombol `W/A/S/D` saat kamu nyetir manual. Idle frame tidak disimpan kecuali pakai `--save-idle`.

```powershell
.\.venv\Scripts\python.exe taxiboss.py collect [args]
```

Argumen:

- `--dataset-root PATH` - folder dataset utama. Default: `dataset/`.
- `--session-name NAME` - nama folder session yang persis dipakai. Kalau kosong, dibuat otomatis.
- `--prefix TEXT` - prefix untuk nama session otomatis. Default: `session`.
- `--monitor N` - index monitor dari `mss`. Default: `1`.
- `--list-monitors` - tampilkan monitor yang tersedia lalu keluar.
- `--fps N` - target FPS collect. Default dari `config.COLLECTOR_FPS`.
- `--start-delay N` - delay sebelum mulai rekam. Default dari config.
- `--duration N` - durasi rekam dalam detik. `0` berarti sampai tombol stop.
- `--save-idle` - simpan frame saat tidak ada tombol `W/A/S/D`.
- `--active-only` - alias lama untuk skip idle frame.

### `precompute-ocr`

Membaca speedometer dari setiap image dataset, crop memakai `SPEEDOMETER_ROI`, OCR warna digit `#FF636A`, lalu menulis `session_cache.json`.

```powershell
.\.venv\Scripts\python.exe taxiboss.py precompute-ocr [args]
```

Argumen:

- `--dataset-root PATH` - folder dataset utama. Default: `dataset/`.
- `--cache-name NAME` - nama file cache di setiap session. Default: `session_cache.json`.
- `--allow-missing-tesseract` - tetap tulis cache walaupun Tesseract tidak ada. Hanya pakai ini kalau sengaja ingin fallback value.
- `--workers N` - jumlah worker process OCR paralel. Default: maksimal `4` atau jumlah CPU kalau lebih kecil. Pakai `1` saat debugging.
- `--opencv-opencl` - minta OpenCV memakai OpenCL untuk preprocessing jika tersedia. Ini bukan GPU OCR penuh: Tesseract tetap CPU-bound, jadi `--workers` tetap memakai CPU process.
- `--ocr-padding N` - perluas `SPEEDOMETER_ROI` sebelum OCR. Default `0`. Pakai `4`, `8`, atau `12` kalau angka kepotong di pinggir crop.

OCR mencoba beberapa varian preprocessing, jadi tidak bergantung pada satu mask saja:

- `gray_otsu` - threshold grayscale ringan.
- `red_prominence` - mask pixel yang kanal merahnya dominan.
- `color_mask_raw` - mask HSV sekitar `#FF636A`.
- `color_mask_clean` - mask `#FF636A` dengan cleanup morphology.
- `color_mask_clean_inverted` - versi inverted untuk kasus Tesseract lebih suka text gelap.

Catatan GPU: Intel Arc bisa terbaca sebagai OpenCL device, tetapi engine OCR yang dipakai adalah Tesseract. Tesseract tidak menjalankan pengenalan angka di GPU. Jadi saat `--opencv-opencl` aktif, yang mungkin dibantu GPU hanya sebagian preprocessing OpenCV; proses OCR utama tetap jalan di CPU worker.

Jika OCR gagal dan masuk `fallback_prior` / `fallback_default`, terminal akan menampilkan path image yang gagal, misalnya:

```text
fallback row=10 source=fallback_prior speed=77.0 image=E:\...\frame_00000010.png
```

### `fix-ocr-cache`

OCR ulang entry cache dengan source tertentu. Default source adalah `fallback_prior`.

```powershell
.\.venv\Scripts\python.exe taxiboss.py fix-ocr-cache [args]
```

Argumen:

- `--dataset-root PATH` - folder dataset utama.
- `--cache-name NAME` - nama file cache yang diedit.
- `--source TEXT` - source cache yang ditarget. Default: `fallback_prior`.
- `--dry-run` - scan tanpa menulis perubahan.
- `--backup` - buat file `.bak` sebelum cache ditulis ulang.
- `--ocr-mode MODE` - mode OCR repair: `basic`, `advanced`, atau `exhaustive`. Default: `advanced`.
- `--failure-list PATH` - file JSON daftar kegagalan OCR dan path image. Default: `artifacts/fallback_prior_failures.json`.

Mode OCR repair:

- `basic` - hanya pakai `SPEEDOMETER_ROI` persis dari `config.py`.
- `advanced` - mencoba padding ROI `0`, `4`, `8`, dan `12` pixel. Ini cocok untuk mayoritas gagal OCR.
- `exhaustive` - mencoba padding ROI `0`, `4`, `8`, `12`, `16`, dan `24` pixel. Pakai ini untuk kasus bandel, tapi bisa ikut menangkap warna merah lain di sekitar speedometer.

Contoh yang biasanya paling aman:

```powershell
.\.venv\Scripts\python.exe taxiboss.py fix-ocr-cache --backup --ocr-mode advanced
```

Untuk kasus yang masih gagal:

```powershell
.\.venv\Scripts\python.exe taxiboss.py fix-ocr-cache --backup --ocr-mode exhaustive
```

Jika OCR ulang gagal, terminal menampilkan `cache`, `image_key`, `image`, dan error supaya kamu bisa buka screenshot dan edit cache manual.

### `reset-cache`

Menghapus `session_cache.json` di semua session dataset. Secara default backup `.bak` juga dihapus.

```powershell
.\.venv\Scripts\python.exe taxiboss.py reset-cache [args]
```

Argumen:

- `--dataset-root PATH` - folder dataset utama.
- `--cache-name NAME` - nama file cache yang dihapus. Default: `session_cache.json`.
- `--keep-backups` - hapus cache utama saja, backup `.bak` tetap disimpan.
- `--dry-run` - tampilkan file yang akan dihapus tanpa menghapus.

Contoh aman sebelum benar-benar hapus:

```powershell
.\.venv\Scripts\python.exe taxiboss.py reset-cache --dry-run
```

### `debug-roi`

Debug semua ROI dari satu screenshot: main view, minimap, dan speedometer. Command ini juga menjalankan OCR speedometer dan menulis hasilnya ke JSON.

```powershell
.\.venv\Scripts\python.exe taxiboss.py debug-roi <image> [args]
```

Argumen:

- `image` - path screenshot penuh yang ingin dicek.
- `--output-dir PATH` - folder output debug. Default: `artifacts/roi_debug`.

Output:

- `all_rois_full.png` - screenshot penuh dengan kotak `main_view`, `minimap`, dan `speedometer`.
- `main_view_crop.png` - crop main view asli.
- `main_view_resized.png` - main view setelah resize untuk model.
- `main_view_mask.png` - mask jalan/main view.
- `minimap_crop.png` - crop minimap asli.
- `minimap_resized.png` - minimap setelah resize untuk model.
- `minimap_mask.png` - mask jalan minimap.
- `speedometer_crop.png` - crop speedometer asli.
- `speedometer_zoom4x.png` - speedometer diperbesar.
- `speedometer_ocr_threshold.png` - mask OCR angka speedometer.
- `speedometer_ocr_gray_otsu.png` - varian threshold grayscale.
- `speedometer_ocr_red_prominence.png` - varian mask merah dominan.
- `speedometer_ocr_color_mask_raw.png` - varian mask warna mentah.
- `speedometer_ocr_color_mask_clean.png` - varian mask warna yang dibersihkan.
- `speedometer_ocr_color_mask_clean_inverted.png` - varian mask inverted.
- `speedometer_ocr.json` - hasil OCR: `speed`, `raw_text`, status Tesseract, warna digit, dan koordinat ROI.

### `audit`

Meringkas kesehatan dataset: jumlah session, total row, distribusi label, source OCR, cache missing, dan image missing.

```powershell
.\.venv\Scripts\python.exe taxiboss.py audit [args]
```

Argumen:

- `--dataset-root PATH` - folder dataset utama.

### `train`

Melatih model dari dataset dan cache speed.

```powershell
.\.venv\Scripts\python.exe taxiboss.py train [args]
```

Argumen:

- `--dataset-root PATH` - folder dataset utama.
- `--output PATH` - checkpoint output. Default: `artifacts/best_model.pt`.
- `--epochs N` - jumlah epoch.
- `--learning-rate N` - learning rate AdamW.
- `--val-fraction N` - proporsi session untuk validation.
- `--seed N` - random seed split/training.
- `--weighted-sampler` - sampling rare action lebih sering.

### `export`

Mengubah checkpoint PyTorch menjadi ONNX dan OpenVINO IR.

```powershell
.\.venv\Scripts\python.exe taxiboss.py export [args]
```

Argumen:

- `--checkpoint PATH` - checkpoint PyTorch. Default: `artifacts/best_model.pt`.
- `--onnx PATH` - output ONNX. Default: `artifacts/taxiboss_model.onnx`.
- `--openvino-dir PATH` - folder output OpenVINO. Default: `artifacts/openvino`.

### `infer`

Menjalankan model OpenVINO real-time dan menekan tombol `W/A/S/D`.

```powershell
.\.venv\Scripts\python.exe taxiboss.py infer [args]
```

Argumen:

- `--model-xml PATH` - model OpenVINO `.xml`. Default: `artifacts/openvino/taxiboss_model.xml`.
- `--device TEXT` - device OpenVINO, contoh `AUTO`, `CPU`, `GPU`, `NPU`.
- `--monitor N` - index monitor capture.
- `--fps-limit N` - limit FPS inference.

## Test

Jalankan semua test:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Yang dites:

- Crop ROI: main view, minimap, dan speedometer sesuai koordinat `config.py`.
- OCR speedometer: warna `#FF636A` terdeteksi, warna lain diabaikan, mask OCR dikirim ke Tesseract, dan teks speed diparse.
- Precompute OCR: image full-size dicrop ke `SPEEDOMETER_ROI`, cache ditulis dengan speed/source/row_index/raw OCR, fallback OCR mencatat path image, dan precompute menolak Tesseract yang hilang kecuali diberi flag.
- Debug ROI: output semua ROI, mask main/minimap, threshold speedometer, dan `speedometer_ocr.json` dibuat.
- Reset cache: `session_cache.json` dan backup `.bak` bisa dihapus lewat command khusus.
- Dataset loader: session ditemukan, image path diresolve, label konflik dibersihkan, speed cache dipakai, train/validation dipisah per session.
- Model: forward pass shape statis `[main, minimap, speed] -> logits W/A/S/D`.
- Fix cache: entry `fallback_prior` bisa di-OCR ulang, resolve via `row_index`, path image kegagalan tercatat, dan repair digit artifact.
- CLI: semua workflow ada di satu entrypoint `taxiboss.py`, help text punya contoh command.

## Catatan Penting

- Koordinat ROI mengasumsikan screenshot 2880x1800. Kalau resolusi Roblox berubah, update hanya di `config.py`.
- Package Python `pytesseract` berbeda dari binary Tesseract. Kalau OCR gagal, install Tesseract OCR Windows lalu pastikan `tesseract.exe` ada di PATH atau set `TESSERACT_CMD`.
- File hasil training/export/debug ada di `artifacts/`, yang memang di-ignore dari git.
