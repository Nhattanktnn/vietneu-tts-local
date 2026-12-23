# VieNeu-TTS Local (v3 Turbo Pro — ONNX CPU)

Studio & API tổng hợp giọng nói tiếng Việt (+ tiếng Anh) chạy thuần **ONNX Runtime trên CPU** — không cần GPU, không cần PyTorch, sẵn sàng tích hợp vào Web / AI Training Studio.

## Cách 1: Tải bản chạy ngay không cần cài Python (Khuyên dùng cho Windows)
1. Vào mục **[Releases](https://github.com/Nhattanktnn/vietneu-tts-local/releases)** ở cột bên phải GitHub.
2. Tải file **`VieNeu-TTS-v3Turbo-Pro-Portable-Win64_V6.zip`** (~310 MB — đã nhúng sẵn Python 3.14, thư viện ONNX tối giản, model `INT8` offline và **129 giọng tiếng Việt**).
3. Giải nén ra thư mục **ngoài OneDrive** (ví dụ `D:\VieNeu-TTS-Pro\`) rồi nhấp đúp **`start.bat`**.

## Tính năng chính
- **129 giọng tiếng Việt sẵn có (100% offline):** gồm **25 giọng gốc VieNeu** (Bắc–Trung–Nam) + **104 giọng cộng đồng** (`voice_packs/community_vi_pack.json`, nhiều sắc thái *mặc định / Hào hứng / Điềm tĩnh*, hỗ trợ thả thêm mọi file `*.json` vào `voice_packs/`).
- **Clone giọng cố định & Trộn 2 giọng (Voice Blender):** thu âm trực tiếp từ Micro hoặc trộn tỷ lệ 2 giọng bất kỳ.
- **Tốc độ nhanh trên CPU (`INT8` / `FP32`):** Streaming thời gian thực (`/v1/tts-stream`, ra tiếng sau ~0.4s) kèm bộ đệm chống giật `350 ms` và nút Dừng tức thì.
- **Chỉnh tốc độ (`0.75× – 1.50×`) & Cao độ (`-3 → +3` bán cung):** thuật toán WSOLA $O(1)$ thuần NumPy + `soxr` (không cần `librosa`/`numba`), tự cân bằng âm lượng.
- **Đọc phụ đề `.SRT` khớp timeline (Auto-fit tốc độ)**, **Hội thoại đa giọng** (`[Mai Anh]: ...`), và **Đọc bài dài / file `.txt`** có thanh tiến trình `%`.
- **Chống bỏ chữ & Từ điển phát âm (`dictionary.json`):** tự lọc Markdown, URL, emoji; sửa cách đọc từ viết tắt ngay trên Web UI.
- **Disk Cache bền vững (`cache/`)** + xuất **`WAV` / `MP3` / `OGG Opus`** (`48 kHz` / `24 kHz`) + **OpenAI-compatible API (`/v1/audio/speech`)** & `GET /v1/voices`.

---

## Cách 2: Cài đặt & phát triển từ mã nguồn (Git)

```powershell
git clone https://github.com/Nhattanktnn/vietneu-tts-local.git
cd vietneu-tts-local

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps "vieneu>=3.9.0"

.\.venv\Scripts\python.exe launcher.py
```

Hoặc chạy bằng Docker:
```powershell
docker compose up -d --build
```

Mở giao diện tại `http://127.0.0.1:8001` và Swagger API Docs tại `http://127.0.0.1:8001/docs`.

## Quy ước nhánh Git
- **`main`:** bản ổn định (trùng khớp với bản phát hành trong GitHub Releases).
- **`dev`:** nhánh phát triển & kiểm thử tính năng mới trước khi merge vào `main`.
