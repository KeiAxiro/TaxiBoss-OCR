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
.\.venv\Scripts\python.exe taxiboss.py download-ocr-model
.\.venv\Scripts\python.exe taxiboss.py precompute-ocr
.\.venv\Scripts\python.exe taxiboss.py benchmark-ocr --openvino-devices CPU,GPU,NPU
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

Merekam screenshot penuh JPEG high quality dan label tombol `W/A/S/D` saat kamu nyetir manual. Idle frame tidak disimpan kecuali pakai `--save-idle`.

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

### `migrate-images-jpeg`

Mengubah dataset lama non-JPEG menjadi JPEG ringan dibaca, lalu update `driving_log.csv` dan `session_cache.json` supaya key gambar tetap cocok.

```powershell
.\.venv\Scripts\python.exe taxiboss.py migrate-images-jpeg
```

- `--quality N` - kualitas JPEG. Default: `95`.
- `--keep-originals` - jangan hapus PNG lama setelah JPEG terverifikasi.
- `--dry-run` - lihat jumlah file/key yang akan berubah tanpa menulis file.

### `precompute-ocr`

Membaca speedometer dari setiap image dataset, crop memakai `SPEEDOMETER_ROI`, lalu menulis `session_cache.json`. Default branch ini memakai OpenVINO AI OCR, bukan Tesseract.

```powershell
.\.venv\Scripts\python.exe taxiboss.py precompute-ocr [args]
```

Argumen:

- `--dataset-root PATH` - folder dataset utama. Default: `dataset/`.
- `--cache-name NAME` - nama file cache di setiap session. Default: `session_cache.json`.
- `--allow-missing-tesseract` - tetap tulis cache walaupun Tesseract tidak ada. Hanya pakai ini kalau sengaja ingin fallback value.
- `--ocr-engine openvino|tesseract` - backend OCR. Default: `openvino`.
- `--ocr-device AUTO|CPU|GPU|NPU` - device OpenVINO untuk OCR. Default: `AUTO`.
- `--ocr-model text-recognition-0012|text-recognition-resnet-fc` - model OCR OpenVINO. Default yang siap otomatis: `text-recognition-0012`.
- `--ocr-precision FP16|FP32` - precision model OCR. Default: `FP16`.
- `--ocr-model-xml PATH` - path model OCR OpenVINO `.xml` manual.
- `--download-missing-model` - download model `text-recognition-0012` kalau belum ada.
- `--fallback-ocr none|tesseract` - fallback kalau OpenVINO gagal parse speed. Default: `tesseract`.
- `--ocr-async-requests N` - jumlah infer request OpenVINO paralel untuk precompute. Default: `4`. Berguna karena model OCR ini batch statis `1`.
- `--ocr-load-workers N` - jumlah worker thread untuk baca image dan crop speedometer sebelum dikirim ke OpenVINO. Default: `8`.
- `--ocr-batch-size N` - jumlah crop speedometer yang dikirim per burst OCR OpenVINO. Default: `128`.
- `--workers N` - jumlah worker process OCR paralel. Default: maksimal `4` atau jumlah CPU kalau lebih kecil. Pakai `1` saat debugging.
- `--opencv-opencl` - minta OpenCV memakai OpenCL untuk preprocessing jika tersedia. Ini bukan GPU OCR penuh: Tesseract tetap CPU-bound, jadi `--workers` tetap memakai CPU process.
- `--ocr-padding N` - perluas `SPEEDOMETER_ROI` sebelum OCR. Default `0`. Pakai `4`, `8`, atau `12` kalau angka kepotong di pinggir crop.

Download model OCR default:

```powershell
.\.venv\Scripts\python.exe taxiboss.py download-ocr-model
```

Precompute OpenVINO GPU:

```powershell
.\.venv\Scripts\python.exe taxiboss.py precompute-ocr --ocr-engine openvino --ocr-device GPU --fallback-ocr tesseract
```

Precompute OpenVINO NPU:

```powershell
.\.venv\Scripts\python.exe taxiboss.py precompute-ocr --ocr-engine openvino --ocr-device NPU --fallback-ocr tesseract
```

Kalau OpenVINO terasa lambat, coba NPU, async request, loader worker, dan batch yang lebih besar:

```powershell
.\.venv\Scripts\python.exe taxiboss.py precompute-ocr --ocr-engine openvino --ocr-device NPU --ocr-async-requests 4 --ocr-load-workers 8 --ocr-batch-size 128 --fallback-ocr tesseract
```

Catatan performa: `text-recognition-0012` IR memiliki batch statis `1`, jadi program memakai beberapa infer request async, bukan batch tensor besar. Di mesin ini NPU lebih cepat dari GPU/CPU untuk smoke test OCR crop.

Kalau NPU terlihat tidak sampai 100%, itu belum tentu bug. Pipeline masih punya bagian Python/OpenCV yang berjalan di CPU: baca JPEG/PNG, crop ROI, resize, susun tensor, fallback Tesseract, dan tulis cache. Model OCR `text-recognition-0012` juga kecil dan batch-nya statis `1`, jadi NPU sering menunggu pekerjaan berikutnya dari CPU. `benchmark-ocr` bisa terlihat 100% karena crop sudah berada di RAM saat tahap infer diukur, sedangkan `precompute-ocr` harus membaca file dataset sambil berjalan.

Balik ke Tesseract penuh:

```powershell
.\.venv\Scripts\python.exe taxiboss.py precompute-ocr --ocr-engine tesseract
```

OCR mencoba beberapa varian preprocessing, jadi tidak bergantung pada satu mask saja:

- `gray_otsu` - threshold grayscale ringan.
- `red_prominence` - mask pixel yang kanal merahnya dominan.
- `color_mask_raw` - mask HSV sekitar `#FF636A`.
- `color_mask_clean` - mask `#FF636A` dengan cleanup morphology.
- `color_mask_clean_inverted` - versi inverted untuk kasus Tesseract lebih suka text gelap.

Catatan GPU: untuk `--ocr-engine openvino`, inference OCR benar-benar dijalankan oleh OpenVINO pada `AUTO/CPU/GPU/NPU`. Untuk `--ocr-engine tesseract`, Tesseract tetap CPU-bound dan `--opencv-opencl` hanya membantu sebagian preprocessing OpenCV.

### `download-ocr-model`

Mengunduh model OCR OpenVINO default ke `artifacts/ocr_models`.

```powershell
.\.venv\Scripts\python.exe taxiboss.py download-ocr-model [args]
```

Argumen:

- `--ocr-model text-recognition-0012|text-recognition-resnet-fc` - saat ini auto-download hanya tersedia untuk `text-recognition-0012`.
- `--ocr-precision FP16|FP32` - precision IR yang diunduh. Default: `FP16`.

Model `text-recognition-resnet-fc` masih disiapkan sebagai pilihan nama, tetapi belum auto-download karena jalur resminya perlu checkpoint PyTorch besar dan proses conversion Open Model Zoo.

Jika OCR gagal dan masuk `fallback_prior` / `fallback_default`, terminal akan menampilkan path image yang gagal, misalnya:

```text
fallback row=10 source=fallback_prior speed=77.0 image=E:\...\frame_00000010.png
```

### `benchmark-ocr`

Membandingkan OCR OpenVINO di `CPU`, `GPU`, `NPU`, atau `AUTO` melawan Tesseract. Command ini sample image dari dataset, crop `SPEEDOMETER_ROI` satu kali, lalu menjalankan setiap engine pada crop yang sama supaya perbandingannya adil.

```powershell
.\.venv\Scripts\python.exe taxiboss.py benchmark-ocr [args]
```

Argumen:

- `--dataset-root PATH` - folder dataset utama. Struktur dataset tidak diubah.
- `--limit N` - jumlah frame yang disampling. Default: `128`.
- `--seed N` - seed shuffle frame supaya benchmark bisa diulang.
- `--output-dir PATH` - folder artifact benchmark. Default: `artifacts/benchmark_ocr`.
- `--clean` - hapus folder output dulu sebelum benchmark baru ditulis.
- `--include-openvino` / `--no-include-openvino` - aktif/nonaktifkan benchmark OpenVINO.
- `--include-tesseract` / `--no-include-tesseract` - aktif/nonaktifkan benchmark Tesseract.
- `--openvino-devices CPU,GPU,NPU` - daftar device OpenVINO yang dites, dipisah koma. Bisa juga `AUTO`.
- `--ocr-model text-recognition-0012|text-recognition-resnet-fc` - model OCR OpenVINO.
- `--ocr-precision FP16|FP32` - precision model OCR.
- `--ocr-model-xml PATH` - path model OCR `.xml` manual.
- `--download-missing-model` - download `text-recognition-0012` kalau belum ada.
- `--ocr-padding N` - perluas crop speedometer untuk benchmark.
- `--ocr-async-requests N` - jumlah infer request async OpenVINO per device.

Benchmark lengkap OpenVINO CPU/GPU/NPU vs Tesseract:

```powershell
.\.venv\Scripts\python.exe taxiboss.py benchmark-ocr --clean --limit 256 --openvino-devices CPU,GPU,NPU --ocr-async-requests 4
```

Benchmark NPU saja tanpa Tesseract:

```powershell
.\.venv\Scripts\python.exe taxiboss.py benchmark-ocr --clean --limit 512 --openvino-devices NPU --no-include-tesseract --ocr-async-requests 8
```

Output artifact:

- `benchmark_summary.json` - ringkasan waktu load/crop, compile model, infer, items/sec, jumlah parsed, dan jumlah failed.
- `benchmark_predictions.csv` - semua prediksi per image untuk setiap engine/device.
- `samples/` - sample crop speedometer, `openvino_focus`, dan varian preprocessing umum.
- `debug/openvino_CPU/predictions.csv` - prediksi detail OpenVINO CPU.
- `debug/openvino_GPU/predictions.csv` - prediksi detail OpenVINO GPU.
- `debug/openvino_NPU/predictions.csv` - prediksi detail OpenVINO NPU.
- `debug/tesseract_CPU/predictions.csv` - prediksi detail Tesseract.
- `debug/*/failures/` - crop dan mask OCR untuk sample yang gagal diparse oleh engine/device tersebut.
- `debug/comparisons/openvino_*_vs_tesseract.csv` - perbandingan OpenVINO vs Tesseract untuk mencari disagreement.

Cara membaca hasil:

- `load_crop_sec` besar berarti bottleneck ada di baca image/crop Python, bukan di OpenVINO.
- `compile_sec` besar tapi `infer_sec` kecil normal untuk GPU/NPU; compile hanya dibayar sekali di awal run.
- `items_per_sec` dihitung dari waktu OCR inference saja.
- `parsed/failed` penting dibaca bareng speed. Engine tercepat belum tentu paling aman kalau parsing-nya gagal.
- `agreement_with_tesseract` bukan ground truth mutlak, tapi membantu mencari frame yang perlu dicek manual.
- NPU utilization rendah biasanya karena model kecil, batch statis `1`, dan CPU belum cukup cepat mengirim crop berikutnya.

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
- `--ocr-engine openvino|tesseract` - backend OCR repair.
- `--ocr-device AUTO|CPU|GPU|NPU` - device OpenVINO untuk OCR repair.
- `--ocr-model text-recognition-0012|text-recognition-resnet-fc` - model OCR repair.
- `--ocr-precision FP16|FP32` - precision model OCR.
- `--ocr-model-xml PATH` - path model OCR manual.
- `--download-missing-model` - download `text-recognition-0012` kalau belum ada.
- `--fallback-ocr none|tesseract` - fallback repair saat OpenVINO gagal parse speed.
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
- `speedometer_openvino_focus.png` - crop ketat berdasarkan warna `#FF636A` untuk retry OpenVINO saat ROI mentah gagal.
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

Melatih model dari dataset dan cache speed. Training memakai PyTorch, bukan OpenVINO. OpenVINO dipakai setelah model diekspor untuk inference/runtime.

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
- `--device auto|cpu|xpu|cuda` - device PyTorch untuk training. Default: `auto`.
- `--batch-size N` - batch size training. Batch lebih besar sering membuat XPU lebih sibuk.
- `--num-workers N` - jumlah worker DataLoader untuk decode JPEG/PNG, crop ROI, mask OpenCV, dan augmentasi.
- `--log-interval N` - tampilkan progress batch setiap N step.
- `--weighted-sampler` - sampling rare action lebih sering.

Catatan device:

- Jika PyTorch yang terinstall adalah build CPU, training akan memakai CPU walaupun OpenVINO bisa melihat Intel Arc/NPU.
- Intel Arc untuk training butuh PyTorch build yang mendukung `torch.xpu`. OpenVINO GPU/NPU tidak otomatis membuat PyTorch training jalan di GPU.
- NPU umumnya dipakai untuk inference OpenVINO, bukan training PyTorch model ini.
- GPU/XPU usage rendah saat training biasanya karena CPU masih sibuk baca JPEG full screenshot, crop ROI, membuat mask OpenCV, dan augmentasi. Model training-nya kecil, jadi XPU sering selesai lebih cepat daripada DataLoader menyiapkan batch berikutnya.

Contoh paksa CPU:

```powershell
.\.venv\Scripts\python.exe taxiboss.py train --device cpu
```

Contoh pakai Intel Arc jika PyTorch XPU sudah tersedia:

```powershell
.\.venv\Scripts\python.exe taxiboss.py train --device xpu
```

Contoh yang lebih agresif untuk membuat XPU lebih sibuk:

```powershell
.\.venv\Scripts\python.exe taxiboss.py train --device xpu --batch-size 128 --num-workers 4 --log-interval 5
```

Kalau RAM penuh atau worker Windows terasa berat, turunkan `--batch-size` ke `64` atau `--num-workers` ke `2`.
Kalau DataLoader worker bermasalah di Windows, jalankan ulang dengan `--num-workers 0`; lebih lambat, tapi paling sederhana untuk debugging.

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
- `--ocr-engine openvino|tesseract` - backend OCR speedometer runtime. Default: `openvino`.
- `--ocr-device AUTO|CPU|GPU|NPU` - device OpenVINO OCR runtime.
- `--ocr-model text-recognition-0012|text-recognition-resnet-fc` - model OCR runtime.
- `--ocr-precision FP16|FP32` - precision model OCR.
- `--ocr-model-xml PATH` - path model OCR manual.
- `--fallback-ocr none|tesseract` - fallback runtime jika OpenVINO gagal parse speed.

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
- Benchmark OCR: OpenVINO CPU/GPU/NPU dan Tesseract dibandingkan pada crop yang sama, summary/CSV/debug artifact ditulis.
- Dataset loader: session ditemukan, image path diresolve, label konflik dibersihkan, speed cache dipakai, train/validation dipisah per session.
- Model: forward pass shape statis `[main, minimap, speed] -> logits W/A/S/D`.
- Fix cache: entry `fallback_prior` bisa di-OCR ulang, resolve via `row_index`, path image kegagalan tercatat, dan repair digit artifact.
- CLI: semua workflow ada di satu entrypoint `taxiboss.py`, help text punya contoh command.

## Catatan Penting

- Koordinat ROI mengasumsikan screenshot 2880x1800. Kalau resolusi Roblox berubah, update hanya di `config.py`.
- Package Python `pytesseract` berbeda dari binary Tesseract. Kalau OCR gagal, install Tesseract OCR Windows lalu pastikan `tesseract.exe` ada di PATH atau set `TESSERACT_CMD`.
- File hasil training/export/debug ada di `artifacts/`, yang memang di-ignore dari git.

## Aturan Migrasi Hybrid C++ + Python

Bagian ini sengaja ditaruh di bawah sebagai prompt/aturan untuk agentic AI berikutnya kalau project ini mau diubah menjadi hybrid C++ + Python.

Tujuan utama: Python tetap menjadi CLI dan orkestrator workflow, sedangkan hot path yang lambat dipindahkan ke native C++.

Aturan wajib:

- Jangan ubah struktur `dataset/`. Semua session lama harus tetap terbaca.
- Jangan hapus `taxiboss.py`; pertahankan semua command dan flag yang sudah ada.
- Jangan hapus Tesseract. Tesseract tetap menjadi backend pilihan/fallback walaupun default OCR memakai OpenVINO.
- Jangan rewrite training PyTorch ke C++ pada tahap awal. Fokus percepatan ada di image decode/crop/preprocess/OCR/inference runtime.
- Cache `session_cache.json` harus tetap kompatibel dengan format sekarang.
- Artifact benchmark/debug tetap berada di `artifacts/` dan nama output utama jangan diganti tanpa migration note.
- Semua perubahan native harus punya parity test terhadap implementasi Python.

Target C++ tahap pertama:

- Buat modul native bernama `taxiboss_native` via `pybind11`.
- Pindahkan crop ROI, resize, color conversion, dan preprocessing speedometer ke C++ OpenCV.
- Pindahkan OpenVINO OCR runtime ke C++: compile model sekali, buat async infer request pool, dan expose fungsi batch/async ke Python.
- Expose pilihan device `CPU`, `GPU`, `NPU`, dan `AUTO` dari Python ke C++ tanpa mengubah flag CLI.
- Pertahankan fallback Tesseract di Python dulu agar rollback mudah.
- Pakai `benchmark-ocr` sebagai alat ukur utama sebelum dan sesudah native module.

Target C++ tahap kedua:

- Pindahkan preprocess main view/minimap/speed tensor untuk `infer` ke C++.
- Pertimbangkan OpenVINO C++ Runtime untuk model driving utama.
- Jika capture layar menjadi bottleneck, baru evaluasi native capture path. Jangan sentuh dulu sebelum benchmark membuktikan perlu.
- Tambahkan profiling per tahap: load/decode, crop, preprocess, OCR infer, parse, cache write.

Struktur yang disarankan:

```text
native/
  CMakeLists.txt
  src/
    taxiboss_native.cpp
    roi.cpp
    ocr_openvino.cpp
    preprocess.cpp
  include/
    roi.hpp
    ocr_openvino.hpp
    preprocess.hpp
```

Prompt untuk agentic AI berikutnya:

```text
Kamu sedang mengubah project TaxiBoss menjadi hybrid C++ + Python.

Konteks:
- Python CLI utama ada di taxiboss.py dan harus tetap menjadi entrypoint.
- Struktur dataset tidak boleh diubah.
- OCR default memakai OpenVINO, tapi Tesseract tetap wajib tersedia sebagai backend/fallback.
- Benchmark utama adalah command: python taxiboss.py benchmark-ocr --clean --limit 256 --openvino-devices CPU,GPU,NPU.
- Artifact benchmark/debug harus tetap ditulis ke artifacts/benchmark_ocr.

Tugas:
1. Tambahkan modul native taxiboss_native memakai pybind11 dan CMake.
2. Pindahkan hot path OCR ke C++: crop SPEEDOMETER_ROI, resize/preprocess OCR, OpenVINO async infer request pool.
3. Expose API Python yang kompatibel dengan flag taxiboss.py sekarang: CPU/GPU/NPU/AUTO, model_xml, async_requests, padding.
4. Pertahankan fallback Tesseract di Python.
5. Tambahkan parity test antara hasil crop/preprocess Python dan C++.
6. Jalankan benchmark sebelum/sesudah dan simpan artifact debug.
7. Jangan ubah struktur dataset, cache schema, atau nama command CLI.

Ukuran keberhasilan:
- Semua pytest lulus.
- benchmark-ocr tetap menghasilkan benchmark_summary.json, benchmark_predictions.csv, samples/, dan debug/.
- OpenVINO OCR native minimal sama akuratnya dengan Python path.
- Ada angka perbandingan items/sec sebelum dan sesudah native module.
```
