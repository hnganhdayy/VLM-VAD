# VLM-VAD

Đề tài NCKH sinh viên năm học 2026 – 2027, nhóm Vision: phát hiện bất thường trong video bằng mô hình Vision-Language, theo hướng training-free (không huấn luyện trên dữ liệu bất thường), dùng VLM/LLM nhỏ chạy local.

Ý tưởng lấy từ LAVAD. Video được cắt thành các đoạn ngắn, mỗi đoạn lấy vài khung hình, VLM mô tả nội dung, LLM chấm điểm bất thường, rồi điểm được làm mịn theo thời gian. Đề tài thử thay các model lớn của LAVAD bằng model nhỏ hơn và so sánh chi phí với hiệu năng.

Kết quả mỗi lần chạy gồm mô tả từng đoạn, bảng điểm (`predictions/video.csv`), các khoảng thời gian nên xem lại và đồ thị `score.png`.

## Tiến độ

| Nội dung trong đề cương | Tình trạng |
| --- | --- |
| Khung đánh giá AUC mức frame và AP (`vlm_vad/metrics.py`) | Đã làm, có kiểm thử |
| Pipeline kiểu LAVAD++ với VLM/LLM nhỏ (Qwen2.5-VL 3B, Qwen2.5 3B) | Chạy được bằng Ollama |
| Prompt mô tả khung hình và phân loại bất thường (`vlm_vad/prompts/`) | Đang làm |
| So sánh ablation (5 cấu hình) | Có khung chạy, chưa chạy đủ |
| Đánh giá trên UCF-Crime | Chưa chạy đầy đủ |
| Tái lập LAVAD từ dữ liệu trung gian của tác giả | Chưa làm |
| Tái lập VadCLIP bằng đặc trưng CLIP có sẵn | Chưa làm |
| Dùng điểm LAVAD++ làm nhãn giả để huấn luyện VadCLIP | Chưa làm |
| Mở rộng sang XD-Violence, thêm âm thanh (tùy chọn) | Chưa làm |
| Demo Gradio | Chưa làm (hiện chỉ có demo dòng lệnh) |

Lưu ý: demo hiện tại chỉ để kiểm tra chương trình chạy đúng, chưa phải kết quả khoa học. Điểm bất thường do model tự đưa ra, chưa hiệu chuẩn thành xác suất. Nhánh Hugging Face/Colab chưa chạy thử. Chi tiết trong [VERIFICATION.md](VERIFICATION.md).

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

Trên Windows có thể bấm `START_MODEL.cmd` để bật Ollama, sau đó `RUN_DEMO.cmd` và nhập đường dẫn video (Enter để dùng clip mẫu).

Trên Ubuntu/WSL 2:

```
bash scripts/run_ubuntu.sh --video data/video_test.mp4
```

Xem thêm [CHAY_NHANH.md](CHAY_NHANH.md) và [UBUNTU.md](UBUNTU.md). Bản cài sẵn cho Windows (có Python, Ollama và model) để ở [Releases](https://github.com/hnganhdayy/VLM-VAD/releases).

## Đánh giá

Có sẵn lệnh chạy nhiều video (bị ngắt thì chạy tiếp được), tính AUC/AP, tạo nhãn UCF-Crime và so sánh các cấu hình ablation. Cách dùng ở [docs/USAGE.md](docs/USAGE.md), kế hoạch baseline ở [docs/BASELINES.md](docs/BASELINES.md).

Chạy kiểm thử:

```
.\.venv\Scripts\python.exe -m pytest
```

## Cấu trúc

- `scripts/demo.py`: chạy một video
- `vlm_vad/`: code chính (đọc video, kết nối model, pipeline, prompt, tính AUC/AP)
- `configs/`: cấu hình model
- `examples/`: kết quả mẫu
- `tests/`: kiểm thử

Repo không chứa video gốc của UCF-Crime hay XD-Violence. Tập dữ liệu cần tải riêng từ nguồn chính thức.

## Tham khảo

[Đề cương NCKH](https://docs.google.com/document/d/1SNYo3ucxi7CAIBIFQHCN9CzX6eVhK51Z/edit), [LAVAD](https://github.com/lucazanella/lavad), [VadCLIP](https://github.com/nwpu-zxr/VadCLIP), [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct). Danh sách đầy đủ trong `references.bib`.

Code dùng giấy phép MIT. Model và thư viện đi kèm giữ giấy phép riêng (xem `third_party/`).
