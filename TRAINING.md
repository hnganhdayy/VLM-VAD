# Phân biệt xung đột và tai nạn trong video giám sát

## Cách giải thích đề tài trong một phút

Em muốn biết một mô hình nhỏ chạy trên máy cá nhân có thể giúp người xem lọc video giám sát hay không. Em dùng CLIP để mô tả hình ảnh bằng các con số, rồi huấn luyện bộ phân loại trên 48 video có nhãn. Khi kiểm tra thêm 40 video, mô hình phân loại đúng 31. Lỗi đáng chú ý nhất là 7 video bình thường bị xếp vào nhóm tai nạn. Em thử chỉ cho mô hình xem đoạn nằm ngoài thời gian sự kiện. Cả tám clip có sự kiện vẫn giữ nguyên nhãn dự đoán. Kết quả cho thấy cần kiểm tra kỹ khả năng mô hình dựa vào bối cảnh. Để kiểm tra thời điểm, em dùng thêm Qwen đánh giá từng đoạn và đối chiếu với video gốc.

Đây là lời gợi ý. Khi trình bày, hãy nói rõ phần đã tự kiểm chứng, phần đã dùng Codex hỗ trợ viết mã, chạy thử và chuẩn bị slide, cùng phần tham khảo từ công trình khác.

## 1. Chạy trên máy hiện tại

1. Mở `E:\VLM-VAD\REVIEW_UBUNTU.cmd` trên Windows.
2. Chọn một video trong máy. Không cần đổi tên. Có thể thử `data\ucf_pilot\RoadAccidents021_x264.mp4`.
3. Giữ mục **CLIP đã huấn luyện (phân loại cả video)** và nhấn **Phân tích video**. Máy đã có mô hình và thư viện. Chế độ này không cần Ollama.
4. Mở `runs\review_...\ket-qua.txt` để đọc nhãn và ba điểm. File `video.json` dành cho chương trình. Bản `video.mp4` bỏ âm thanh, có ghi kết quả chung xuyên suốt clip. Dòng nhãn không có nghĩa sự việc xảy ra ở mọi khung hình.
5. Muốn tìm mốc thời gian, chọn lại video rồi chọn **7B (toàn cảnh)** hoặc **7B (vùng chuyển động)**. Xem `timeline.csv`, `events.txt` và video gốc. Hai cách chạy độc lập.

Trong Ubuntu, nếu đặt tệp tại `E:\VLM-VAD\data\camera.mp4`, dùng

```bash
cd /mnt/e/VLM-VAD
bash scripts/learn.sh --video "data/camera.mp4" --output "runs/clip_$(date +%s)" --render
```

Mỗi lần dự đoán CLIP cần một thư mục đầu ra mới. Mô hình luôn chọn một trong ba nhóm, kể cả khi video nằm ngoài phạm vi nghiên cứu. Ví dụ cháy, cướp hoặc đột nhập không có nhãn riêng ở nhánh này.

## 2. Chính xác thì máy đã học gì?

| Phần | Cách hoạt động | Tệp chính |
|---|---|---|
| Dữ liệu | Đối chiếu danh sách train chính thức. Chọn 20 tệp nhỏ mỗi nhóm theo dung lượng. Mỗi tệp thứ năm dành cho chọn tham số. | `scripts/training_data.py` |
| Lấy mẫu | Lấy tối đa 16 ảnh cách đều, cắt giữa về 224 × 224. Một sự kiện ngắn có thể rơi giữa hai ảnh hoặc ở mép bị cắt. | `vlm_vad/learned.py` |
| CLIP | Mã hóa mỗi ảnh thành 512 số rồi chuẩn hóa độ dài vector. Trọng số CLIP giữ nguyên. | `data/learn/clip.onnx` |
| Ghép đặc trưng | Tính trung bình và độ lệch chuẩn theo thời gian cho mỗi trong 512 số. Mỗi clip thu được 1.024 số. Đảo thứ tự ảnh không làm thay đổi hai thống kê này. | `features()` |
| Huấn luyện | Hồi quy logistic đa lớp điều chỉnh 3 × 1.024 trọng số và 3 hệ số chặn. Mục tiêu là giảm lỗi dự đoán nhãn video và hạn chế trọng số quá lớn. | `scripts/train_video.py` |
| Dự đoán | Với mỗi lớp, lấy tổng có trọng số của 1.024 đặc trưng cộng hệ số chặn. Softmax chuyển ba giá trị thành các điểm có tổng bằng 1. Chọn điểm lớn nhất. | `models/video_head.npz`, `scripts/predict_video.py` |

Ví dụ RoadAccidents021 có điểm bình thường 0,227, xung đột 0,334 và tai nạn 0,439. Máy chọn tai nạn vì 0,439 cao nhất. Chưa hiệu chuẩn các điểm thành xác suất đúng. Ngưỡng 0,65 thuộc chế độ Qwen và không áp dụng cho CLIP.

## 3. Tách dữ liệu và đọc kết quả

| Tập | Bình thường | Xung đột | Tai nạn | Mục đích |
|---|---:|---:|---:|---|
| Train | 16 | 16 | 16 | Học trọng số |
| Validation | 4 | 4 | 4 | Chọn mức điều chuẩn |
| Thử ban đầu | 4 | 4 | 4 | Kiểm tra 12 clip đã từng dùng phát triển Qwen |
| Kiểm tra mở rộng | 20 | 1 | 19 | Kiểm tra trọng số đã cố định trên 40 clip khác |

Ba giá trị C là 1, 10 và 100 đều cho macro-F1 0,915 trên tập validation. Chọn giá trị đầu tiên là 1. Kết quả ban đầu là 12/12. Sau đó giữ nguyên trọng số và kiểm tra 40 clip khác. Không có tệp trùng mã SHA-256 giữa các tập. Cách kiểm tra này chưa loại được các cảnh cùng camera hay các bản mã hóa lại. Việc ưu tiên tệp nhỏ cũng có thể làm lệch mẫu.

### Đọc ma trận nhầm lẫn của 40 video mới

| Nhãn gốc / Dự đoán | Bình thường | Xung đột | Tai nạn |
|---|---:|---:|---:|
| Bình thường | 11 | 2 | 7 |
| Xung đột | 0 | 1 | 0 |
| Tai nạn | 0 | 0 | 19 |

- **Accuracy** là số đúng trên tổng số. Cộng đường chéo được 31/40, tức 77,5%.
- **Recall tai nạn** trả lời trong 19 clip tai nạn thật, mô hình tìm thấy bao nhiêu. Kết quả là 19/19 trong mẫu này.
- **Precision tai nạn** trả lời trong 26 lần máy báo tai nạn, bao nhiêu lần đúng. Kết quả là 19/26, khoảng 73,1%.
- **Macro-F1** lấy trung bình F1 của từng lớp với trọng số bằng nhau. F1 dung hòa precision và recall. Ba giá trị là 0,710, 0,500 và 0,844, trung bình xấp xỉ 0,685.
- Có 9/20 clip bình thường bị báo nhầm. Một clip xung đột trong tập mở rộng quá ít để kết luận.

Xem số liệu gốc trong [audit.csv](results/supervised/audit.csv), [audit.json](results/supervised/audit.json) và [videos.csv](results/supervised/videos.csv). Tập thăm dò và tập mở rộng có cơ cấu khác nhau, không dùng chênh lệch hai điểm để nói mô hình xuống cấp.

## 4. Phép thử quan trọng khi bảo vệ

Chạy `scripts/test_context.py` trên tám clip có sự kiện của tập ban đầu. Với mỗi clip, so sánh đoạn liên tục dài nhất trong nhãn và đoạn dài nhất ngoài nhãn. Mô hình vẫn dự đoán cùng nhóm cho cả tám cặp. Ở RoadAccidents128, điểm tai nạn trong nhãn là 0,422, ngoài nhãn là 0,421. Đây là dấu hiệu mô hình có thể dựa vào bối cảnh hoặc dấu vết sau sự kiện. Chưa chứng minh được nguyên nhân. Xem [kết quả theo đoạn](results/supervised/context.csv).

Qwen2.5-VL 7B đánh giá tối đa chín khung hình mỗi đoạn 5 giây. Chế độ vùng chuyển động dò nơi thay đổi độ sáng nhiều giữa các ảnh liên tiếp rồi giữ một khung cắt cố định cho đoạn đó. Khi không đủ chuyển động, máy dùng toàn ảnh. Cách này có thể bắt nhầm người đi qua. Trên sáu clip nhóm A cả hai cách khớp 4/6. Nhóm B có 5/6 khi dùng toàn ảnh, 6/6 khi chọn vùng chuyển động. ROC-AUC và AP ở [bảng đối chứng](results/paired/comparison.json) đo việc xếp hạng bất thường theo khung hình. Các số này khác nhiệm vụ phân loại cả video của CLIP.

## 5. Cài mới trên Ubuntu và huấn luyện lại

Trên máy hiện tại chỉ cần vào thư mục dự án rồi chạy `bash scripts/learn.sh train` nếu thực sự muốn học lại. Lệnh này ghi lại trọng số và bảng kết quả. Để giữ bản cũ, chạy trong một bản sao của dự án. Trên máy mới dùng Python 3.12 có venv, Git và kết nối mạng.

```bash
git clone -b research/ucf-pilot-review https://github.com/hnganhdayy/VLM-VAD.git
cd VLM-VAD
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[train,plot,dev]'
export VLM_VAD_PYTHON="$VIRTUAL_ENV/bin/python"
python -m pytest -q
bash scripts/learn.sh --video "/duong/dan/video.mp4" --output runs/demo_clip --render
```

Trên máy mới, đặt lại biến VLM_VAD_PYTHON sau khi kích hoạt môi trường ở terminal khác. Lần đầu tải bộ mã hóa khoảng 89 MB. Để tái lập đầy đủ thí nghiệm CLIP, chạy lệnh sau khi xác nhận có quyền dùng dữ liệu nghiên cứu. Video giám sát có thể chứa cảnh bạo lực.

```bash
bash scripts/learn.sh train
```

Lệnh chuẩn bị tập thăm dò, tải dữ liệu train, học bộ phân loại, kiểm tra đoạn ngoài nhãn rồi đánh giá thêm 40 video. Nếu lỗi mạng, chạy lại để dùng các tệp hợp lệ đã lưu. Thời gian chạy lại với đặc trưng lưu sẵn không đại diện cho lần đầu.

### Tái lập riêng thí nghiệm Qwen

Cần dịch vụ trong [UBUNTU.md](UBUNTU.md) và dữ liệu đã chuẩn bị ở bước trước.

```bash
for layout in grid motion; do
  folder=check_grid
  if [ "$layout" = motion ]; then folder=motion_a; fi
  bash scripts/events.sh --layout "$layout" --manifest data/ucf_pilot/events.csv --output "runs/$folder"
  bash scripts/events.sh --layout "$layout" --manifest data/ucf_pilot/extra.csv --output "runs/${layout}_b"
done
"$VLM_VAD_PYTHON" scripts/compare_events.py
```

## 6. Câu hỏi hội đồng có thể đặt ra

**Có train mô hình thật không?** Có. Bộ phân loại học từ nhãn video. CLIP đã học trước và được giữ cố định. Phần Qwen dùng trọng số có sẵn.

**Điểm nào là phần nhóm có thể trình bày?** Cách tách dữ liệu, cách tổng hợp đặc trưng, bộ phân loại ba nhóm, phép thử bối cảnh và phân tích báo nhầm. Không nhận là tác giả của CLIP, Qwen hay UCF-Crime. Nêu rõ mức sử dụng AI theo quy định của trường.

**Có đúng hướng đề cương không?** Đây là nhánh học có giám sát theo nhãn video. Đề cương còn hướng huấn luyện VadCLIP bằng nhãn giả từ LAVAD++. Nhánh hiện tại chưa làm bước đó. Cần thống nhất với giảng viên trước khi dùng làm phương pháp chính.

**Nên cải tiến gì?** Thêm nhiều cảnh xe chạy bình thường vào tập train, giữ riêng camera mới để kiểm tra, thử đặc trưng giữ thứ tự thời gian và đo tỷ lệ báo nhầm. Giữ nguyên 40 clip đã báo cáo, dùng dữ liệu mới khi xác nhận cải tiến.

Nguồn gồm [UCF-Crime và danh sách chia tập](https://huggingface.co/datasets/AllenXeon/ucf_crime/tree/84441ac4fa14521ff8cf2373b53eb0894c3ecd3d), [nhãn thời gian UCF](https://www.crcv.ucf.edu/projects/real-world/Temporal_Anomaly_Annotation_For_Testing_Videos.zip) và [bộ mã hóa CLIP dạng ONNX](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/6b7c523703ae26e39be4b03774966f8571c7f523). Trọng số phân loại do dự án học được lưu trong repo. Video thật và bộ mã hóa tải riêng.
