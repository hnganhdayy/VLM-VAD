# Xem lại xung đột và tai nạn giao thông

## Chạy một video trên máy đã cấu hình

Mở `REVIEW_UBUNTU.cmd` trên Windows, chọn video trong máy rồi chọn chế độ toàn cảnh để dùng Qwen2.5-VL 7B. Danh sách cũng có mục 3B tổng quát và mục CLIP cho cả video. Video gốc giữ nguyên. Cần WSL Ubuntu-24.04. Chế độ Qwen cần thêm Ollama đang hoạt động. Lần đầu tải mô hình vào bộ nhớ có thể lâu.

Hoặc lưu video ở `E:\VLM-VAD\data\camera.mp4` rồi gõ trong Ubuntu

```bash
cd /mnt/e/VLM-VAD
bash scripts/events.sh --video "data/camera.mp4" --output "runs/camera_$(date +%s)" --render
```

- Mở thư mục vừa tạo trong `E:\VLM-VAD\runs`. Đọc `events.txt` để tìm khoảng thời gian và xem `video.mp4` (bản xem lại không âm thanh). Đối chiếu video gốc trước khi kết luận.
- `timeline.csv` có từng đoạn, nhóm dự đoán tiếng Việt, điểm và mô tả gốc bằng tiếng Anh. Cột cảnh báo bằng 1 khi điểm từ 0,65. Điểm thể hiện mức bất thường do mô hình gán, chưa hiệu chuẩn thành xác suất. Mô tả có thể sai.
- `video.png` là đồ thị. `summary.json` lưu nhóm ở đoạn đạt điểm cao nhất và danh sách các khoảng cần xem lại. Nếu nhiều nhóm bằng điểm, tiêu đề lấy đoạn đầu tiên. Hãy xem cả danh sách khi có nhiều sự việc.
- Muốn chạy tiếp khi bị ngắt, dùng lại chính xác tên thư mục kết quả cũ sau `--output`. Đổi video, mô hình hay cách lấy mẫu thì dùng thư mục mới. Khi chạy lại, thời gian tóm tắt chỉ tính lần gọi hiện tại.

## Cài đặt Ubuntu trên máy khác

Cần Python 3.10 trở lên, pip, venv, curl và Ollama. Từ thư mục dự án trong hệ thống tệp Linux, chạy

```bash
python3 -m venv ~/.venvs/vlm-vad
source ~/.venvs/vlm-vad/bin/activate
python -m pip install -e '.[plot,dev]'
export VLM_VAD_PYTHON="$VIRTUAL_ENV/bin/python"
export OLLAMA_HOST=127.0.0.1:11437
ollama list || echo "Mở terminal khác và chạy OLLAMA_HOST=127.0.0.1:11437 ollama serve"
ollama pull qwen2.5vl:7b
python -m pytest -q
```

Nếu dịch vụ chưa chạy, khởi động trước khi pull. Để dùng nhánh 3B, tải thêm `ollama pull qwen2.5vl:3b` và `ollama pull qwen2.5:3b`. Mỗi lần mở terminal mới cần kích hoạt lại venv và đặt hai biến môi trường như trên. Trên máy WSL đã cấu hình, dùng `source /opt/vlm-vad-venv/bin/activate` và dịch vụ hệ thống có sẵn.

## Tái chạy thử nghiệm sáu video

Dữ liệu giám sát có thể chứa cảnh gây khó chịu. Chỉ tải khi có quyền sử dụng cho nghiên cứu. Không đưa video thật lên GitHub.

```bash
source /opt/vlm-vad-venv/bin/activate  # trên máy WSL đã cấu hình
python scripts/prepare_pilot.py --events
for layout in grid sequence short; do
  bash scripts/events.sh --layout "$layout" --manifest data/ucf_pilot/events.csv --output "runs/check_$layout" --render
done
```

Dùng [nhãn thời gian UCF](https://www.crcv.ucf.edu/projects/real-world/Temporal_Anomaly_Annotation_For_Testing_Videos.zip) và [bản video theo phiên bản](https://huggingface.co/datasets/AllenXeon/ucf_crime/tree/84441ac4fa14521ff8cf2373b53eb0894c3ecd3d). Script chọn hai tệp nhỏ theo dung lượng mỗi nhóm sau khi lọc danh sách có nhãn và loại ba mã Video 722, Robbery102, Burglary079. Mẫu thiên về clip ngắn. Giả định nhãn bắt đầu từ frame 1, tính cả hai đầu. Các video thuộc tập test đã được dùng để phát triển, cần báo cáo riêng khi đánh giá độc lập.

Ba cấu hình đều dùng mô hình thị giác trực tiếp. Grid gộp tối đa 9 ảnh trong 5 giây, sequence gửi riêng từng ảnh, short gộp tối đa 4 ảnh trong 2,5 giây. Prompt cũng khác nên chưa thể quy thay đổi cho một yếu tố. Tên tệp và nhãn chỉ dùng cho quản lý và đánh giá. Một video sự kiện được tính khớp nếu nhóm điểm cao nhất đúng và ít nhất một cảnh báo đúng nhóm giao với nhãn từ một frame trở lên. Với video bình thường, cần không có cảnh báo. Điều kiện này vẫn cho phép cảnh báo thừa. ROC-AUC và AP gộp tất cả frame, chỉ đo bất thường nhị phân.

Đây là nhánh thử nghiệm bổ sung cho pipeline mô tả rồi chấm điểm bằng hai mô hình 3B. Chưa tái lập đầy đủ LAVAD hay VadCLIP. Mã và lời nhắc có sự hỗ trợ của Codex. Trọng số được tải riêng qua Ollama.

## Chọn trước một vùng đường cho camera cố định

Thêm `--roi trái trên phải dưới` với bốn số từ 0 đến 1 tính theo chiều rộng và chiều cao, gốc ở góc trên bên trái. Ví dụ dưới đây giữ 62% chiều rộng bên trái và 40% chiều cao phía trên. Khung vàng trên video kết quả đánh dấu vùng được phân tích. Hoạt động ngoài khung bị bỏ qua. Bỏ tham số này để dùng toàn ảnh.

```bash
bash scripts/events.sh --video data/ucf_pilot/RoadAccidents021_x264.mp4 --roi 0 0 0.62 0.40 --output runs/road_a --render
bash scripts/events.sh --video data/ucf_pilot/RoadAccidents128_x264.mp4 --roi 0.43 0.22 0.83 0.65 --output runs/road_b --render
```

Chọn vùng cố định trước khi đánh giá camera mới. Hai ví dụ trên đã xem trước dữ liệu và chỉ dùng để phân tích lỗi.
