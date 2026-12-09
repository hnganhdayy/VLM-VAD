# Baseline theo đề cương

Các repo tác giả là tham chiếu độc lập; không đổi tên mã của họ thành mã của nhóm. Lưu commit, môi trường, nguồn dữ liệu, checkpoint và lệnh đã chạy trong nhật ký thực nghiệm.

## VadCLIP — weakly-supervised

Nguồn: https://github.com/nwpu-zxr/VadCLIP

1. Clone repo tác giả vào `external/VadCLIP` (bị loại khỏi Git của nhóm).
2. Tạo môi trường riêng theo yêu cầu repo. Không trộn dependency vào môi trường VLM-VAD nếu xung đột.
3. Tải CLIP features và checkpoint từ liên kết README tác giả, cập nhật đường dẫn danh sách dữ liệu và tùy chọn.
4. UCF-Crime: `python ucf_test.py` để đánh giá checkpoint; `python ucf_train.py` để huấn luyện lại.
5. XD-Violence dùng `xd_test.py` và `xd_train.py` tương ứng.
6. Ghi kết quả quan sát được, không chép điểm bài báo vào cột “reproduced”.

Để dùng bộ metrics chung, xuất điểm **đã căn chỉnh theo frame** thành `video_id.npy` và cung cấp manifest nhãn. Không tự repeat feature score theo một hằng số tùy ý: phải giữ đúng phép nội suy/upsampling và độ dài trong evaluator của tác giả.

## LAVAD — training-free

Nguồn: https://github.com/lucazanella/lavad

Repo tác giả cung cấp dữ liệu trung gian cho UCF-Crime/XD-Violence và pipeline bảy bước. Dùng tài liệu, environment và script tác giả cho tái lập. Không cần chạy lại toàn bộ model lớn nếu chỉ kiểm chứng score/metrics từ artifact sẵn có.

Đối chiếu theo các giai đoạn: caption → textual index → clean captions → temporal summaries/scoring → summary index → refinement → evaluation. Script nằm trong `slurm/<dataset>` và hướng dẫn custom video nằm trong `scripts` của repo tác giả.

Repo VLM-VAD hiện chưa có importer tự động cho toàn bộ artifact LAVAD. Chỉ viết adapter sau khi kiểm tra file thật và quy ước timestamp/frame trong code tác giả. Có thể đánh giá điểm đã được chuyển chính xác sang `.npy` bằng CLI chung.

## Quy tắc bảng kết quả

Tách riêng bảng training-free và weakly-supervised. Phương pháp dùng điểm training-free để huấn luyện trên dữ liệu có nhãn thuộc thí nghiệm hybrid/giám sát tương ứng, không còn tự nhận là strictly training-free.

Các liên kết dữ liệu ngoài có thể thay đổi và có điều kiện riêng. Repo này không phân phối lại video, đặc trưng hoặc checkpoint của tác giả.
