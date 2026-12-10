# VLM-VAD

Dự án NCKH về phát hiện bất thường trong video bằng mô hình Vision–Language, viết bằng Python.

Chương trình chia video thành các đoạn ngắn, lấy một số khung hình để mô tả nội dung, rồi chấm điểm bất thường cho từng đoạn. Kết quả gồm mô tả, bảng điểm, các khoảng thời gian cần xem lại và đồ thị.

## Chạy trên máy đã cài sẵn

Mở thư mục `E:\VLM-VAD`:

1. Chạy `START_MODEL.cmd` để bật Ollama. Nếu server đã chạy thì bỏ qua bước này.
2. Chạy `RUN_DEMO.cmd`, nhập đường dẫn video. Nhấn Enter nếu muốn dùng clip mẫu.
3. Mở thư mục kết quả được in ra: `score.png` là đồ thị, `predictions/video.csv` là bảng điểm.

Muốn chạy bằng Python trong PyCharm:

```powershell
.\.venv\Scripts\python.exe scripts/demo.py --config configs/portable.yaml
```

Xem [CHAY_NHANH.md](CHAY_NHANH.md) để chọn interpreter và thay video.

## Chạy trên Ubuntu / WSL 2

Xem [UBUNTU.md](UBUNTU.md) để cài từ đầu, cấu hình Ollama và chạy video thật. Máy đã cấu hình trên ổ E có thể dùng `bash scripts/run_ubuntu.sh --video data/video_test.mp4`.

## Tải bản đầy đủ

[GitHub Releases](https://github.com/hnganhdayy/VLM-VAD/releases) chứa bộ Windows gồm code, Python, thư viện, Ollama, hai model và demo. Bộ tải chia thành nhiều phần; tải đủ các phần rồi làm theo `RESTORE.ps1` và hướng dẫn đi kèm.

Code vẫn có thể tải riêng bằng **Code → Download ZIP** hoặc `git clone`. Bộ đầy đủ lớn vì có cả trọng số model. Môi trường đóng gói dành cho Windows x64; hướng dẫn bên dưới dùng để cài mới trên máy khác.

## Cài từ mã nguồn

Dùng Python 3.10 trở lên. Ví dụ trên Windows:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,plot]"
```

Cài [Ollama](https://ollama.com/download), mở server, tải hai model:

```text
ollama pull qwen2.5vl:3b
ollama pull qwen2.5:3b
```

Chạy video của bạn:

```powershell
.\.venv\Scripts\python.exe scripts/demo.py --config configs/local_ollama.yaml --video data/my_video.mp4
```

Trên Linux dùng `.venv/bin/python` thay cho `.venv\Scripts\python.exe`.

## Các file chính

| File/thư mục | Chức năng |
|---|---|
| `scripts/demo.py` | Điểm bắt đầu để chạy một video |
| `vlm_vad/video.py` | Đọc video và lấy khung hình |
| `vlm_vad/backends.py` | Kết nối model |
| `vlm_vad/pipeline.py` | Sinh mô tả, chấm điểm, lưu kết quả |
| `vlm_vad/metrics.py` | Tính AUC/AP và ánh xạ điểm về frame |
| `configs/` | Chọn model và tham số |
| `examples/` | Clip và kết quả demo |
| `tests/` | Kiểm thử |

## Thực nghiệm

Có lệnh chạy nhiều video, chạy tiếp khi bị ngắt, đánh giá AUC/AP, tạo nhãn UCF và so sánh năm cấu hình ablation. Chi tiết ở [docs/USAGE.md](docs/USAGE.md).

Bản hiện tại đã chạy thử bằng Ollama và qua 18 kiểm thử. Chưa đánh giá trên toàn bộ UCF-Crime/XD-Violence; demo hình học chỉ kiểm tra chương trình chạy được. Điểm là mức bất thường do model đưa ra, không phải xác suất đã được hiệu chuẩn. Nhánh Hugging Face/Colab chưa chạy kiểm chứng. Xem [VERIFICATION.md](VERIFICATION.md).

## Tài liệu tham khảo

- [Đề cương NCKH](https://docs.google.com/document/d/1SNYo3ucxi7CAIBIFQHCN9CzX6eVhK51Z/edit)
- [LAVAD](https://github.com/lucazanella/lavad), [VadCLIP](https://github.com/nwpu-zxr/VadCLIP)
- [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)

Pipeline này lấy ý tưởng từ LAVAD, chưa phải bản tái lập đầy đủ của bài báo. Kế hoạch baseline ở [docs/BASELINES.md](docs/BASELINES.md).

Mã nguồn dự án dùng giấy phép MIT. Model, Ollama, Python và thư viện đi kèm giữ giấy phép riêng; thông tin model có trong `third_party/`.
