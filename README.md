# VLM-VAD

Đề tài NCKH của nhóm Vision (năm học 2026 – 2027): phát hiện bất thường trong video bằng mô hình Vision-Language, chạy local bằng Ollama.

Chương trình cắt video thành các đoạn ngắn, lấy vài khung hình trong mỗi đoạn, cho model mô tả nội dung rồi chấm điểm xem đoạn đó có bất thường không. Chạy xong sẽ có file mô tả, bảng điểm (`predictions/video.csv`), các đoạn nên xem lại và đồ thị `score.png`.

## Cài đặt

Cần Python 3.10 trở lên và [Ollama](https://ollama.com/download).

```
git clone https://github.com/hnganhdayy/VLM-VAD.git
cd VLM-VAD
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev,plot]"
```

Trên Linux thay `.\.venv\Scripts\python.exe` bằng `.venv/bin/python`.

Tải hai model:

```
ollama pull qwen2.5vl:3b
ollama pull qwen2.5:3b
```

## Chạy

```
.\.venv\Scripts\python.exe scripts/demo.py --config configs/local_ollama.yaml --video data/my_video.mp4
```

Trên Windows cũng có thể bấm `START_MODEL.cmd` để bật Ollama, rồi `RUN_DEMO.cmd` và nhập đường dẫn video (Enter để dùng clip mẫu).

Trên Ubuntu/WSL 2:

```
bash scripts/run_ubuntu.sh --video data/video_test.mp4
```

Xem thêm [CHAY_NHANH.md](CHAY_NHANH.md) và [UBUNTU.md](UBUNTU.md). Bản cài sẵn cho Windows (có cả Python, Ollama và model) để ở [Releases](https://github.com/hnganhdayy/VLM-VAD/releases).

## Cấu trúc

- `scripts/demo.py`: chạy một video
- `vlm_vad/`: code chính (đọc video, kết nối model, pipeline, tính AUC/AP)
- `configs/`: cấu hình model
- `examples/`: clip và kết quả mẫu
- `tests/`: kiểm thử

## Đánh giá

Có sẵn lệnh chạy nhiều video, tính AUC/AP, tạo nhãn UCF-Crime và so sánh 5 cấu hình ablation, xem [docs/USAGE.md](docs/USAGE.md). Kế hoạch baseline ở [docs/BASELINES.md](docs/BASELINES.md).

## Còn thiếu

- Chưa đánh giá đầy đủ trên UCF-Crime và XD-Violence. Demo hiện tại chỉ để kiểm tra code chạy được.
- Điểm bất thường do model tự đưa ra, chưa hiệu chuẩn.
- Nhánh Hugging Face/Colab chưa chạy thử.
- Ý tưởng lấy từ LAVAD nhưng chưa phải bản tái lập đầy đủ.

Chi tiết trong [VERIFICATION.md](VERIFICATION.md).

## Tham khảo

[Đề cương NCKH](https://docs.google.com/document/d/1SNYo3ucxi7CAIBIFQHCN9CzX6eVhK51Z/edit), [LAVAD](https://github.com/lucazanella/lavad), [VadCLIP](https://github.com/nwpu-zxr/VadCLIP), [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct). Danh sách đầy đủ trong `references.bib`.

Code dùng giấy phép MIT. Model và thư viện đi kèm giữ giấy phép riêng (xem `third_party/`).
