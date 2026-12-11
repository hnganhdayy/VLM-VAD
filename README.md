Giới thiệu

VLM-VAD là mã nguồn của đề tài nghiên cứu phát hiện bất thường trong video (Video Anomaly Detection) bằng mô hình Vision-Language (VLM). Hệ thống không cần huấn luyện riêng cho từng tập dữ liệu: mô hình VLM được dùng để mô tả nội dung video, sau đó nội dung này được chấm điểm mức độ bất thường theo thời gian.

Toàn bộ suy luận chạy cục bộ qua Ollama, không phụ thuộc dịch vụ trả phí bên ngoài.

Cách hoạt động
Video  →  Chia đoạn ngắn  →  Lấy khung hình  →  VLM mô tả nội dung
                                                        ↓
        Đồ thị, bảng điểm  ←  Chấm điểm bất thường theo từng đoạn
Chia video thành các đoạn ngắn theo thời gian.
Lấy một số khung hình đại diện trong mỗi đoạn.
Dùng VLM để mô tả nội dung từng đoạn.
Dùng mô hình ngôn ngữ để chấm điểm bất thường cho từng đoạn.
Xuất kết quả: mô tả, bảng điểm, các khoảng thời gian cần xem lại và đồ thị.
Đầu ra
File	Nội dung
score.png	Đồ thị điểm bất thường theo thời gian
predictions/<video>.csv	Bảng điểm từng đoạn
Mô tả và khoảng thời gian	Nội dung từng đoạn và các đoạn nên xem lại
Trạng thái hiện tại

Phần này nói rõ phạm vi đã làm và chưa làm, để người đọc hiểu đúng mức độ hoàn thiện của dự án.

Đã có

Pipeline chạy hoàn chỉnh từ video đến kết quả, suy luận bằng Ollama.
Công cụ đánh giá (AUC, AP), ánh xạ điểm từ đoạn về mức frame.
Chạy hàng loạt nhiều video và chạy tiếp khi bị ngắt.
Công cụ tạo nhãn cho UCF-Crime.
Khung so sánh năm cấu hình ablation.
18 kiểm thử tự động, đều đạt.

Chưa có

Chưa đánh giá đầy đủ trên UCF-Crime và XD-Violence. Demo hình học hiện tại chỉ kiểm tra chương trình chạy đúng, không phải kết quả khoa học.
Điểm bất thường là mức do mô hình đưa ra, chưa được hiệu chuẩn thành xác suất.
Nhánh Hugging Face/Colab chưa được chạy kiểm chứng.
Pipeline lấy ý tưởng từ LAVAD, chưa phải bản tái lập đầy đủ của bài báo gốc.

Chi tiết xem VERIFICATION.md.

Yêu cầu
Python 3.10 trở lên
Ollama
Hệ điều hành: Windows hoặc Linux (Ubuntu/WSL 2)
Nên có GPU để chạy nhanh hơn
Cài đặt
1. Cài mã nguồn
bash
git clone https://github.com/hnganhdayy/VLM-VAD.git
cd VLM-VAD

python -m venv .venv

Windows:

powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev,plot]"

Linux:

bash
.venv/bin/python -m pip install -e ".[dev,plot]"
2. Cài mô hình

Mở Ollama server và tải hai mô hình:

bash
ollama pull qwen2.5vl:3b
ollama pull qwen2.5:3b
Chạy nhanh
Chạy trên video của bạn

Windows:

powershell
.\.venv\Scripts\python.exe scripts/demo.py --config configs/local_ollama.yaml --video data/my_video.mp4

Linux:

bash
.venv/bin/python scripts/demo.py --config configs/local_ollama.yaml --video data/my_video.mp4
Chạy bằng script có sẵn (Windows)
Chạy START_MODEL.cmd để bật Ollama (bỏ qua nếu server đã chạy).
Chạy RUN_DEMO.cmd, nhập đường dẫn video hoặc nhấn Enter để dùng clip mẫu.
Mở thư mục kết quả được in ra để xem đồ thị và bảng điểm.
Ubuntu / WSL 2
bash
bash scripts/run_ubuntu.sh --video data/video_test.mp4

Xem UBUNTU.md để cài đặt từ đầu. Xem CHAY_NHANH.md để chọn interpreter trong PyCharm và thay video.

Bản đóng gói đầy đủ

GitHub Releases có bộ Windows gồm mã nguồn, Python, thư viện, Ollama, hai mô hình và demo. Bộ tải được chia thành nhiều phần; tải đủ rồi làm theo RESTORE.ps1 và hướng dẫn đi kèm. Bộ này dành cho Windows x64.

Thực nghiệm

Repo hỗ trợ:

Chạy hàng loạt nhiều video, chạy tiếp khi bị ngắt giữa chừng.
Đánh giá AUC và AP, ánh xạ điểm từ đoạn về nhãn mức frame.
Tạo nhãn cho bộ dữ liệu UCF-Crime.
So sánh năm cấu hình ablation.

Hướng dẫn chi tiết các lệnh ở docs/USAGE.md. Kế hoạch baseline ở docs/BASELINES.md.

Cấu trúc thư mục
Đường dẫn	Chức năng
vlm_vad/video.py	Đọc video và lấy khung hình
vlm_vad/backends.py	Kết nối mô hình
vlm_vad/pipeline.py	Sinh mô tả, chấm điểm, lưu kết quả
vlm_vad/metrics.py	Tính AUC/AP và ánh xạ điểm về frame
scripts/demo.py	Điểm bắt đầu để chạy một video
configs/	Chọn mô hình và tham số
examples/	Clip và kết quả demo
tests/	Kiểm thử tự động
docs/	Tài liệu hướng dẫn
third_party/	Thông tin giấy phép của mô hình và thư viện
Kiểm thử
bash
.venv/bin/python -m pytest

Trên Windows dùng .\.venv\Scripts\python.exe -m pytest.

Hướng phát triển
Đánh giá đầy đủ trên UCF-Crime và XD-Violence, báo cáo AUC/AP.
Chạy đủ ablation và phân tích đóng góp từng thành phần.
So sánh với các baseline (LAVAD, VadCLIP).
Thử mô hình VLM lớn hơn và các prompt khác nhau.
Phân tích định tính và các trường hợp lỗi.
Tài liệu tham khảo
LAVAD
VadCLIP
Qwen2.5-VL
Đề cương NCKH

Danh sách đầy đủ ở references.bib.
