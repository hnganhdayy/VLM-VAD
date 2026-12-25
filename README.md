# VLM-VAD

[Ứng dụng Ubuntu, gán nhãn video và chạy VideoMAE](LOCAL.md)

Trên cùng 40 video, CLIP phân loại đúng 31, VideoMAE đúng 26. Cả hai giữ nguyên bộ mã hóa. Ứng dụng dùng CLIP. [Xem dự đoán VideoMAE](results/videomae/extra.json).

[Kết quả UCF-Crime và lệnh chạy ablation](EXPERIMENTS.md) · [Bảng điểm 290 video](results/ucf290/evaluation.json)

Với 16 ảnh mỗi video và 8 đoạn, bộ phân loại CLIP đạt ROC-AUC 0,779 và AP 0,170 theo khung hình trên 290 video. Trong 178 video thuộc ba nhóm đã học, mô hình phân loại đúng 110 và báo nhầm 68/150 video bình thường. Thử nghiệm Qwen A0–A4 dùng riêng sáu video.

Phân loại video giám sát thành bình thường, xung đột hoặc tai nạn giao thông. Bộ phân loại hồi quy logistic học trên đặc trưng CLIP cố định. Nhánh Qwen riêng giúp xem lại từng đoạn theo thời gian.

[Chạy thử, huấn luyện và giải thích kết quả](TRAINING.md) · [Thử nghiệm trên 40 video mới](results/supervised/audit.json) · [Đối chứng Qwen](results/paired/comparison.json)

Máy Windows đã cấu hình WSL Ubuntu-24.04 có thể mở `REVIEW_UBUNTU.cmd` và chọn chế độ CLIP. Trọng số phân loại có sẵn trong `models/video_head.npz`. Khi chạy lần đầu trên máy mới, chương trình tải bộ mã hóa CLIP riêng.

Dùng 48 video để học, 12 video chọn tham số. Sau lần thử ban đầu trên 12 clip, mô hình nhận đúng 31/40 video mới. Có 9/20 clip bình thường bị báo nhầm. Mô hình chỉ phân loại cả clip và chưa đủ cơ sở để cảnh báo tự động.

## Nhánh Qwen không huấn luyện thêm

Ý tưởng lấy từ LAVAD. Video được cắt thành các đoạn ngắn, mỗi đoạn lấy vài khung hình, VLM mô tả nội dung từng đoạn, LLM dựa trên mô tả (có xét cả đoạn lân cận) để chấm điểm bất thường và gán nhãn, sau đó điểm được làm mịn theo thời gian. Đề tài thay các model lớn của LAVAD bằng model nhỏ (Qwen2.5-VL 3B và Qwen2.5 3B qua Ollama) để xem đánh đổi giữa chi phí và hiệu năng.

Mỗi lần chạy cho ra mô tả từng đoạn, điểm bất thường, các khoảng thời gian nên xem lại và đồ thị `score.png`.

## Phân biệt xung đột và tai nạn giao thông

[Hướng dẫn chạy video và đọc kết quả](EVENTS.md) · [Kết quả thử trên sáu video](PILOT.md)

Trên máy Windows đã cấu hình Ubuntu, mở `REVIEW_UBUNTU.cmd`, chọn video và chọn chế độ toàn cảnh để xem lại bằng mô hình 7B. Nhánh này phân loại trực tiếp từng đoạn. Các lệnh bên dưới dành cho pipeline 3B.

## Tiến độ

| Nội dung | Tình trạng |
| --- | --- |
| Khung đánh giá AUC mức frame và AP (`vlm_vad/metrics.py`) | Đã làm, có kiểm thử |
| Kiểm tra random / oracle (`python -m vlm_vad sanity-check`) | Đã làm |
| Pipeline: caption, chấm điểm, làm mịn, chạy tiếp khi bị ngắt | Chạy được bằng Ollama, đã thử trên mẫu UCF-Crime nhỏ |
| Prompt phân loại 13 lớp bất thường của UCF-Crime | Đã có |
| Công cụ chạy nhiều video, tạo nhãn UCF-Crime, kế hoạch ablation 5 cấu hình | Đã thử một số cấu hình trên mẫu nhỏ |
| Đánh giá AUC/AP trên UCF-Crime | Đã chạy 5 cấu hình CLIP trên 290 video. Qwen mới chạy thăm dò |
| Tái lập LAVAD, VadCLIP; dùng điểm làm nhãn giả để huấn luyện VadCLIP | Chưa làm |
| Mở rộng XD-Violence, thêm âm thanh (tùy chọn) | Chưa làm |
| Demo Gradio | Chưa làm (hiện chỉ có demo dòng lệnh) |

Lưu ý:
- Clip demo chỉ dùng để kiểm tra code chạy đúng, không đánh giá được khả năng nhận ra bạo lực hay tai nạn.
- Điểm bất thường là mức do model đưa ra (càng cao càng bất thường), chưa hiệu chuẩn thành xác suất.
- Đã kiểm chứng trên Windows, Python 3.12, GPU NVIDIA RTX 5060 Ti 16 GB. Chưa thử trên máy chỉ có CPU.
- Nhánh Hugging Face và notebook Colab chưa chạy thử.

Chi tiết trong [VERIFICATION.md](VERIFICATION.md).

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

Bật Ollama, rồi chạy với video của bạn:

```
.\.venv\Scripts\python.exe scripts/demo.py --config configs/local_ollama.yaml --video data/my_video.mp4
```

Trên Windows có thể bấm `START_MODEL.cmd` để bật Ollama, sau đó `RUN_DEMO.cmd` và nhập đường dẫn video (Enter để dùng clip mẫu).

Trên Ubuntu/WSL 2:

```
bash scripts/run_ubuntu.sh --video data/video_test.mp4
```

Xem thêm [CHAY_NHANH.md](CHAY_NHANH.md) và [UBUNTU.md](UBUNTU.md). Ví dụ kết quả nằm trong `examples/`.

## Đánh giá

Có sẵn các lệnh con trong `python -m vlm_vad`: `infer`, `run` (nhiều video), `evaluate` (AUC/AP toàn cục), `plot`, `sanity-check`, `make-manifest`. Cách dùng ở [docs/USAGE.md](docs/USAGE.md), kế hoạch thí nghiệm ở [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md), baseline ở [docs/BASELINES.md](docs/BASELINES.md).

Chạy kiểm thử:

```
.\.venv\Scripts\python.exe -m pytest
```

## Cấu trúc

- `scripts/`: các lệnh chạy (demo, đánh giá, ablation, tạo nhãn UCF-Crime)
- `vlm_vad/`: code chính (đọc video, kết nối model, pipeline, prompt, metrics)
- `configs/`: cấu hình model và tham số
- `examples/`: clip và kết quả mẫu
- `tests/`: kiểm thử
- `docs/`: tài liệu chi tiết

Repo không chứa dữ liệu UCF-Crime hay XD-Violence. Tập dữ liệu cần tải riêng từ nguồn chính thức và đặt trong `data/` (thư mục này không được đưa lên Git).

## Tham khảo

[Đề cương NCKH](https://docs.google.com/document/d/1SNYo3ucxi7CAIBIFQHCN9CzX6eVhK51Z/edit), [LAVAD](https://github.com/lucazanella/lavad), [VadCLIP](https://github.com/nwpu-zxr/VadCLIP), [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct). Danh sách đầy đủ trong `references.bib`.

Code dùng giấy phép MIT. Model, Ollama và thư viện đi kèm giữ giấy phép riêng (xem `third_party/`).
