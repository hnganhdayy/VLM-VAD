# Chạy dự án trên máy của bạn

Thư mục: `E:\VLM-VAD`. Đây là dự án Python, không cần mở website.

## Cách đơn giản nhất

1. Mở thư mục `E:\VLM-VAD` trong File Explorer.
2. Mở `START_MODEL.cmd`, giữ cửa sổ này trong lúc phân tích. Nếu báo cổng 11435 đang được sử dụng thì kiểm tra server đã chạy; không cần mở thêm server thứ hai. Hiện model đã được tải vào `.runtime/models`.
3. Mở `RUN_DEMO.cmd`.
4. Nhập đường dẫn video, ví dụ `E:\VLM-VAD\data\video_cua_toi.mp4`, rồi Enter. Hoặc chỉ Enter để thử clip hình học có sẵn.
5. Đợi dòng `Da xong`. Kết quả nằm trong thư mục `runs/demo_<thoi_gian>` được in ra.
6. Mở `score.png` xem đồ thị, `predictions/video.csv` xem từng đoạn, điểm và giải thích. Điểm càng cao nghĩa là mô hình đánh giá càng bất thường, không phải xác suất đã được hiệu chuẩn.

Lần đầu model cần thời gian nạp vào GPU. Clip dài sẽ lâu hơn. Clip hình học chỉ kiểm tra chương trình hoạt động, không chứng minh độ chính xác.

## Chạy từ PyCharm

1. File → Open → chọn `E:\VLM-VAD`.
2. Chọn interpreter có sẵn: `E:\VLM-VAD\.venv\Scripts\python.exe`.
3. Mở tab Terminal, dùng PowerShell và chạy:

```powershell
cd E:\VLM-VAD
.\.venv\Scripts\python.exe scripts/demo.py --config configs/portable.yaml
```

Nếu muốn dùng nút Run của PyCharm: chọn script `scripts/demo.py`, Parameters là `--config configs/portable.yaml`, Working directory là `E:\VLM-VAD`, interpreter là `.venv`. Server model vẫn cần chạy trước.

## Muốn sửa ở đâu?

- Thay video: nhập đường dẫn khác khi chạy. Không cần sửa mã nguồn.
- Cấu hình: `configs/portable.yaml`. `segment_seconds` là độ dài mỗi đoạn; `frames_per_segment` là số ảnh lấy trong đoạn; `threshold` là ngưỡng đánh dấu sự kiện.
- Prompt: `vlm_vad/prompts/`. Chú thích và giải thích từ model hiện dùng tiếng Anh.
- Luồng phân tích: `vlm_vad/pipeline.py`.
- Bộ tính AUC/AP: `vlm_vad/metrics.py` và `evaluation.py`.
- Ablation, chạy nhiều video, nhãn UCF và GitHub: xem `README.md`.

Muốn biết độ chính xác phải có video và nhãn thật. Chương trình không tự tạo nhãn để báo AUC đẹp. Nhánh Hugging Face và các benchmark lớn chưa được chạy kiểm chứng trong lần bàn giao này.

## Gửi cho người khác

Đưa mã nguồn lên GitHub; `.gitignore` đã bỏ model, môi trường Python, video và kết quả chạy. Người tải làm theo README để cài Python/thư viện/Ollama và tải model. Hai file `.cmd` dành cho bản Windows portable đã chuẩn bị trên máy này; người dùng Ollama cài thông thường dùng `configs/local_ollama.yaml`.
