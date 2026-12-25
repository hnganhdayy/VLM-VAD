# Xem video trong Ubuntu và tái lập thí nghiệm

## Ứng dụng trên máy

Dùng Ubuntu 24.04 có màn hình đồ họa hoặc WSLg. Làm theo [hướng dẫn Ubuntu](UBUNTU.md) và [chuẩn bị CLIP](TRAINING.md) trước. Các lệnh dưới đây chạy từ thư mục gốc của dự án. Máy đã cấu hình dùng môi trường /opt/vlm-vad-venv.

```bash
sudo apt install python3-tk ffmpeg
bash review.sh
```

Nhấn Ctrl+O để mở video có sẵn trên máy. Chọn Phân tích để đọc kết quả CLIP và Phát lại để xem video. Chọn nhãn rồi nhấn Ctrl+S để ghi một dòng vào runs/annotations/manual.jsonl. Nhãn áp dụng cho cả video. Ứng dụng không tự học từ nhãn vừa nhập. Nút video mẫu cần RoadAccidents021_x264.mp4 ở data/ucf_pilot. Không đưa nhãn chứa đường dẫn cá nhân hoặc video gốc vào Git.

## VideoMAE Base trên CPU

Sau khi chạy các bước học CLIP và kiểm tra mở rộng trong TRAINING.md, cần data/learn/split.csv, các video gốc của 60 mẫu, data/learn/audit và results/supervised/audit.csv. Cài thư viện trong môi trường Ubuntu có sẵn các phụ thuộc của dự án.

```bash
source /opt/vlm-vad-venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.54.1 safetensors
mkdir -p .runtime/mae_weights
for file in config.json preprocessor_config.json model.safetensors; do
  curl -fL "https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics/resolve/488eb9a0565f257b32866000305c8178965eb9f6/$file" -o ".runtime/mae_weights/$file" || break
done
python scripts/mae_pilot.py
python scripts/mae_audit.py
```

Bộ mã hóa [VideoMAE](https://huggingface.co/MCG-NJU/videomae-base-finetuned-kinetics) giữ nguyên trọng số, đầu vào gồm 16 ảnh cách đều. Mô hình học hồi quy logistic trên 48 video. Ba giá trị C cùng đạt macro-F1 0,915 trên 12 video validation nên chọn C bằng 1. Trọng số bộ phân loại được lưu ở models/videomae_head.npz. Dùng kết quả mới trong runs/mae_pilot để so với results/videomae. Khi thay bộ mã hóa hay cách lấy mẫu, dùng thư mục cache mới. Thời gian chạy lại có thể ngắn hơn vì đã có đặc trưng.

| Bộ mã hóa | Số đúng trên 40 | Macro-F1 | Báo nhầm xung đột trong 20 video bình thường |
|---|---:|---:|---:|
| CLIP | 31 | 0,685 | 2 |
| VideoMAE | 26 | 0,519 | 8 |

Mẫu có 20 video bình thường, 19 tai nạn và chỉ một video đánh nhau. Tập này đã dùng để phân tích lỗi. Chưa có kết quả huấn luyện VadCLIP.

## Qwen A0 đến A4

Chuẩn bị đủ 290 video, nhãn và cache theo [EXPERIMENTS.md](EXPERIMENTS.md). Cần máy chủ Ollama cục bộ với hai model và cổng khớp configs/ablation_3b.yaml.

```bash
bash scripts/qwen290.sh
```

Từ cửa sổ thứ hai, chạy `python scripts/progress290.py` hoặc xem runs/qwen290/worker.log. Chạy lại cùng lệnh để tiếp tục sau gián đoạn. A0 đến A3 dùng chung mô tả, A2 và A3 dùng chung điểm thô. Nếu mô hình lặp từ, chương trình thử ghép các ảnh cùng đoạn theo thứ tự, ghi retry_frame_grid và kích thước để kiểm tra ảnh hưởng của cách trình bày. Chỉ đọc runs/qwen290/results.json sau khi cả năm cấu hình hoàn tất và bộ nhãn khớp. Kết quả Qwen công bố trong results/ablation chỉ dùng sáu video.
