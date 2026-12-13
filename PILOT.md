# Thử nghiệm phân loại sự việc trên sáu video UCF-Crime

Mẫu phát triển gồm 3.647 frame, trong đó 784 frame có nhãn bất thường. Dùng Qwen2.5-VL 7B qua Ollama trên Ubuntu, ngưỡng 0,65. [Cách tính và lệnh chạy](EVENTS.md) · [Số liệu từng video](results/ucf6)

| Đầu vào | Bình thường | Xung đột | Tai nạn | Khớp | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Ảnh ghép 3×3 | 2/2 | 2/2 | 0/2 | 4/6 | 0,721 | 0,430 |
| Ảnh rời | 2/2 | 1/2 | 0/2 | 3/6 | 0,380 | 0,206 |
| Ảnh ghép 2×2, đoạn ngắn | 0/2 | 2/2 | 0/2 | 2/6 | 0,416 | 0,192 |

Mỗi cột nhóm đếm số clip khớp theo nhãn và thời gian. Hai cột cuối đo bất thường theo frame. Đây là kết quả thăm dò trên cùng sáu clip, chưa thể suy ra hiệu năng trên 290 video.

## Những lỗi cần chú ý

- Ảnh ghép 3×3 bắt được cả hai clip xung đột nhưng còn báo thừa ở cuối Fighting018. Ảnh rời gán đúng nhóm cho clip này song cảnh báo ở giây 15 đã lệch nhãn.
- Với ảnh ghép 3×3, RoadAccidents021 không có cảnh báo. RoadAccidents128 bị gán nhóm khác. Cả ba cách đọc toàn ảnh đều bỏ sót nhóm tai nạn.
- Sau khi xem video, thử khoanh vùng thủ công ở hai clip giao thông. RoadAccidents021 được gán đúng nhóm ở mức 0,70, RoadAccidents128 vẫn không có cảnh báo (0,10). Không cộng kết quả chọn vùng vào bảng trên.
- Cần kiểm tra thêm cảnh xe đi qua bình thường và tai nạn trên camera mới với vùng quan sát cố định từ trước. Chưa nên dùng kết quả để tự động đưa ra kết luận về sự việc.
