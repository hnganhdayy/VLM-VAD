# Đánh giá trên UCF-Crime

Bài toán phân loại có ba nhãn khớp trực tiếp với bộ phân loại đã huấn luyện, gồm Normal, Fighting và RoadAccidents. Chọn đúng ba nhãn này trong danh sách kiểm tra cho 178 video. Phép đo bất thường nhị phân dùng đủ 290 video, trong đó có 11 nhóm sự kiện mà bộ phân loại không học trực tiếp. Điểm bất thường là 1 trừ điểm Normal. Đây là phép thử khả năng xếp hạng bất thường của mô hình ba lớp. Không suy ra mô hình gọi đúng tên 13 nhóm.

Tập kiểm tra có cả các clip thăm dò đã xem trong quá trình phát triển. Không cộng thêm 52 clip của lần thử trước vào số 290. Bộ phân loại giữ nguyên trọng số của lần đánh giá mở rộng. Kết quả còn phụ thuộc bước chọn ảnh, quy ước gán nhãn và cách gán điểm cho cả đoạn.

## Chạy trên Ubuntu

Dùng môi trường của [hướng dẫn huấn luyện](TRAINING.md). Lệnh dưới dùng đường dẫn trên máy đã cấu hình. Nếu mới cài, kích hoạt venv của máy mới và bỏ dòng source bên dưới. Cần có quyền truy cập UCF-Crime. Các video thật chỉ lưu cục bộ và có thể chứa cảnh bạo lực.

```bash
cd /mnt/e/VLM-VAD
source /opt/vlm-vad-venv/bin/activate
export PYTHONPATH="$PWD/.runtime/learn:$PWD"
python scripts/prepare_pilot.py --events
python scripts/training_data.py
python scripts/ucf290.py
python scripts/report290.py
```

Bước trích đặc trưng dùng danh sách nhãn thời gian của UCF, đối chiếu đúng tên tệp, loại các thư mục sao chép và kiểm tra SHA-256 trước khi dùng. Mỗi video lấy 16 ảnh cách đều. Các tệp .npz trong data/ucf290 lưu vector ảnh để tiếp tục khi bị gián đoạn. Dùng thư mục dữ liệu mới nếu thay bộ mã hóa hoặc quy tắc lấy ảnh.

## Năm cấu hình trên 290 video

Giữ nguyên trọng số và 16 ảnh trên mỗi video. Thử 1 đoạn dùng cả video, 4 đoạn không làm mịn, 4 đoạn có làm mịn, 8 đoạn không làm mịn và 8 đoạn có làm mịn. Hai đến bốn ảnh mỗi đoạn ít hơn số ảnh khi học. Kết quả phản ánh cả việc đổi độ dài đoạn và số ảnh trong đoạn.

- Mỗi khung hình thứ i, đếm từ 0, nhận điểm của đoạn floor(i × số đoạn / số khung hình). Làm mịn dùng trung bình đoạn hiện tại và các đoạn kề có sẵn.
- Nhãn gốc giả định đếm từ 1, tính cả điểm cuối. Nếu nhãn vượt cuối tệp một đến hai khung hình, chỉ tính đến khung hình cuối thật và ghi sai lệch ở clipped_end_frames. Lỗi lớn hơn làm dừng phép đánh giá.
- Ghép toàn bộ khung hình trước khi tính ROC-AUC và AP. Video dài có ảnh hưởng lớn hơn. Kết quả là phép đánh giá với lấy mẫu thưa, không đồng nghĩa với xử lý từng khung hình bằng mô hình.
- [Kết quả tổng hợp](results/ucf290/evaluation.json) và [điểm từng video, từng đoạn](results/ucf290/segments.csv).

## Năm cấu hình Qwen trên sáu clip

Đây là một thí nghiệm thăm dò riêng. Cần Ollama chạy ở cổng 11437 và bộ đôi Qwen 3B. Bộ sáu clip dùng trong thí nghiệm này khác với nhóm A và B của thí nghiệm Qwen 7B.

```bash
python scripts/prepare_pilot.py
python scripts/ablation.py --manifest data/ucf_pilot/pilot.csv --config configs/ablation_3b.yaml --output runs/ablation_12k --execute --resume
python scripts/report_ablation.py --output runs/ablation_12k
```

Mỗi hàng kế thừa hàng trước. A0 dùng câu hỏi chung. A1 thêm 13 nhóm. A2 thêm ngữ cảnh lân cận. A3 làm mịn qua ba đoạn. A4 tăng từ bốn lên tám ảnh. Các lượt dùng chung giới hạn ngữ cảnh 12.288 token. A1 đến A3 dùng lại mô tả ảnh của A0. [Kết quả đo](results/ablation/qwen.json).

Không dùng bảng này để so sánh trực tiếp với CLIP trên 290 video. Chưa chạy Qwen A0–A4 trên 290 video, chưa tái lập LAVAD hay huấn luyện VadCLIP bằng nhãn giả.
