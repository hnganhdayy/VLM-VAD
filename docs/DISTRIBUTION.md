# Bộ Windows đầy đủ

Bộ tải trong Releases gồm code, Python 3.12 x64, môi trường thư viện, Ollama portable, model `qwen2.5vl:3b` và `qwen2.5:3b`, clip thử và kết quả mẫu. Không kèm tài khoản đăng nhập, cache tải xuống, cấu hình IDE hoặc video cá nhân.

1. Tải mọi file `VLM-VAD-windows-full.tar.gz.partNNN`, `VLM-VAD-source.zip`, `bundle-manifest.json`, `RESTORE.ps1` và `HUONG_DAN.txt` trong cùng một release, để chung một thư mục.
2. Mở PowerShell tại thư mục tải, chạy:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\RESTORE.ps1 -Destination E:\VLM-VAD-restored
```

Thư mục đích phải chưa tồn tại. Script kiểm tra SHA256 và kích thước từng phần trước khi ghép, giải nén vào `E:\VLM-VAD-restored\VLM-VAD`, sửa đường dẫn Python và chạy sanity check. Cần chỗ trống cho cả archive đã ghép và thư mục giải nén. Các phần tải gốc và archive ghép được giữ lại.

3. Mở `START_MODEL.cmd`, rồi `RUN_DEMO.cmd` trong thư mục vừa khôi phục.

Bản này dành cho Windows x64. Driver NVIDIA không nằm trong gói; cần driver tương thích để dùng GPU. Máy không có GPU sẽ chạy chậm hơn. Snapshot `.venv` được giữ để khôi phục môi trường đã thử; nếu chạy công cụ Python hãy dùng `.venv\Scripts\python.exe -m ...` vì các console wrapper có thể vẫn chứa đường dẫn máy gốc. Linux/macOS nên cài mới theo README.

Giấy phép của Python và các gói nằm trong runtime/site-packages. Giấy phép model được trích từ metadata model tại `third_party/`. Giấy phép MIT của dự án chỉ áp dụng cho mã của dự án.
