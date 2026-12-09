# Giao thức thực nghiệm

1. Chạy random/oracle của bộ metrics trước. Kiểm tra nhãn một vài video bằng hình và frame boundary.
2. Cố định train/dev/test manifest. Ghi tổng số video, frame, lớp, hash nhãn và các file thiếu. Không tune trên test.
3. Tái lập baseline từ checkpoint trước khi tự huấn luyện hoặc thay mô hình. Kết quả paper, checkpoint và self-trained là ba cột khác nhau.
4. Phần riêng của nhóm: thay từng thành phần, giữ những thành phần khác cố định. Số ảnh, segment duration, context, prompt, model và smoothing đều có thể gây nhiễu so sánh.
5. Chạy ablation trên dev; chốt cấu hình rồi đánh giá test. Không gọi lựa chọn dựa trên nhãn dev là hoàn toàn không dùng dữ liệu khi mô tả protocol.
6. Báo cáo AUC/AP cùng wall time, phần cứng, model revision/digest, precision, số ảnh và số lần gọi. Tách cold start/load time, cached run và uncached run.
7. Giữ caption và raw response để phân tích failure cases. Đừng chỉ trình bày video thành công.

## Những gì pipeline hiện tại không chứng minh

- Điểm LLM không phải xác suất đã hiệu chuẩn.
- Caption có thể bỏ sót hoặc bịa chi tiết. Giải thích không tự chứng minh sự kiện.
- Lấy mẫu frame không đồng nghĩa hiểu chuyển động liên tục.
- Ngữ cảnh hai phía và smoothing đối xứng là offline. Không báo độ trễ real-time từ kết quả này.
- Tăng AUC trên tập con không chứng minh vượt benchmark chuẩn.
- Seed cố định không đảm bảo bitwise reproducibility trên mọi GPU/kernel.
- Caption reuse tiết kiệm tài nguyên nhưng làm thời gian variant không còn là chi phí end-to-end độc lập.

## Đề xuất nhật ký

Mỗi dòng: experiment ID, code commit, dataset split/hash, supervision regime, config file, model digest, hardware, metric, elapsed time, artifact path, ghi chú lỗi. Khi gửi bài, giữ đủ file để người khác dựng lại bảng từ dữ liệu được cấp quyền.
