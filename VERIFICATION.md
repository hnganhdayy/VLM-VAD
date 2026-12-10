# Kiểm chứng bản 0.1.1

Ngày kiểm tra: 10/12/2026. Windows, Python 3.12.16, GPU NVIDIA RTX 5060 Ti 16 GB. Phiên bản thư viện thực tế ở `requirements-tested.txt`; đây là snapshot môi trường đã thử, không bao gồm backend HF tùy chọn.

## Đã chạy

- 18 kiểm thử pytest: chạy tiếp sau lỗi, giữ caption đã xong, từ chối cache khác cấu hình, tái sử dụng caption, điểm sai/NaN, nhầm confidence với anomaly score, căn chỉnh frame, smoothing, global AUC/AP giữ video một lớp, kiểm tra cấu hình, ba quy ước nhãn UCF.
- Sanity check 50.000 frame nhân tạo: random ROC-AUC 0.497482; random AP 0.496983; oracle AUC/AP 1.0. Đây chỉ kiểm tra bộ tính metric.
- Pipeline AI thật bằng Ollama 0.40.21 ở localhost:11435. Caption: `qwen2.5vl:3b` Q4_K_M, digest `fb90415cde1ef08aa669ae74b082d49b158729b6db1ab183c941417d507e71a1`. Chấm điểm: `qwen2.5:3b` Q4_K_M, digest `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b`.
- Clip hình học 12 giây, 144 frame, 12 FPS; lấy 4 ảnh mỗi đoạn, hai đoạn [0,8) và [8,12). Bản cuối trả hai caption mô tả xe chạy, category Normal, anomaly score 0.0. Đã xuất JSON/CSV/NPY và đồ thị PNG ở `runs/smoke_verified` trên máy bàn giao.
- Lần chạy cuối mất 3.203 giây khi model/cache đã nóng; không dùng số này làm benchmark tốc độ độc lập. Lần trước nạp model mất 17.109 giây nhưng dùng prompt cũ, không so sánh trực tiếp.
- Đã thử lệnh tạo manifest và sinh kế hoạch ablation năm cấu hình; chưa chạy cả năm cấu hình trên benchmark.

Lần thử ban đầu cho thấy LLM có thể trả category Normal nhưng score 0.95 do nhầm với độ tin cậy phân loại. Đã làm rõ chiều điểm trong prompt và thêm kiểm tra mâu thuẫn, yêu cầu model trả lại; không tự đảo hoặc kẹp điểm để tạo kết quả đẹp. Artifact cũ vẫn lưu riêng ở `runs/smoke` trên máy, bản kiểm chứng cuối là `runs/smoke_verified`. Đây là sửa lỗi hợp đồng đầu ra trên clip kỹ thuật, không phải tinh chỉnh theo nhãn benchmark.

## Chưa kiểm chứng

- Chưa chạy UCF-Crime/XD-Violence đầy đủ, chưa có AUC/AP thực nghiệm của phương pháp.
- Chưa tái lập LAVAD/VadCLIP chính thức, chưa huấn luyện weakly-supervised.
- Chưa thực thi backend Hugging Face, OpenAI-compatible và notebook Colab; chúng là đường mở rộng có tài liệu, không thuộc phạm vi runtime đã xác nhận.
- Clip thử không kiểm tra khả năng nhận ra bạo lực/tai nạn hoặc tỷ lệ báo động giả trên video thật. Không dùng điểm như kết luận về hành vi con người.

Bản 0.1.1 bổ sung kiểm tra kiểu dữ liệu trong YAML, từ chối video bị thay đổi khi chạy riêng bước chấm điểm, và kiểm tra định dạng mã bằng Ruff. GitHub Actions chạy bộ kiểm thử trên Windows và Ubuntu.
