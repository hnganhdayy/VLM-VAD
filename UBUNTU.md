# Chạy trên Ubuntu / WSL 2

## Máy đã cấu hình trên ổ E

Ubuntu 24.04 WSL được lưu tại `E:\VLM-VAD\.runtime\ubuntu-wsl`.
Mã nguồn dùng chung với Windows: `/mnt/e/VLM-VAD`.
Python Linux: `/opt/vlm-vad-venv/bin/python`.

## Chạy video

Đặt video tại `E:\VLM-VAD\data\video_test.mp4`. Mở Ubuntu và chạy:

```bash
cd /mnt/e/VLM-VAD
bash scripts/run_ubuntu.sh --video data/video_test.mp4
```

Chạy clip mẫu:

```bash
bash scripts/run_ubuntu.sh --video data/smoke.webm
```

Kết quả nằm trong thư mục `runs/demo_<thời gian>` được in khi chạy xong:
`score.png`, `predictions/video.csv`, `predictions/video.json`.
Clip mẫu chỉ dùng kiểm tra hệ thống, không chứng minh độ chính xác của mô hình.

## Mô hình

Ollama chạy dưới dạng dịch vụ Ubuntu, chỉ lắng nghe `127.0.0.1:11437`.
Dịch vụ trên máy này lưu các mô hình 3B và 7B tại `/var/lib/vlm-vad/models` trong ổ đĩa ảo Ubuntu trên E. Cloud đã tắt. [Chạy phân loại xung đột và tai nạn bằng 7B](EVENTS.md).

```bash
OLLAMA_HOST=127.0.0.1:11437 ollama list
OLLAMA_HOST=127.0.0.1:11437 ollama ps
sudo systemctl start ollama
```

Không dùng `.venv` Windows trong Ubuntu. Nếu muốn gọi Python trực tiếp:

```bash
source /opt/vlm-vad-venv/bin/activate
```

Các đường dẫn trên dành riêng cho máy đã cấu hình này. Máy khác cần cài
Python, Ollama, các mô hình và điều chỉnh đường dẫn tương ứng.


## Cài mới trên máy khác

Các lệnh dưới đây chạy trong Ubuntu 24.04. Với Windows, cài Ubuntu bằng
[WSL 2](https://learn.microsoft.com/windows/wsl/install) trước.
Môi trường Python trong bản Release Windows không chạy được trên Linux.

```bash
sudo apt-get update
sudo apt-get install -y python3-venv git curl zstd ffmpeg
git clone https://github.com/hnganhdayy/VLM-VAD.git
cd VLM-VAD
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev,plot]"
```

Cài Ollama theo [hướng dẫn Linux chính thức](https://docs.ollama.com/linux).
Sau đó cấu hình cổng 11437 khớp với `configs/ubuntu_ollama.yaml`:

```bash
sudo mkdir -p /etc/systemd/system/ollama.service.d
sudo tee /etc/systemd/system/ollama.service.d/vlm-vad.conf >/dev/null <<'EOF'
[Service]
Environment="OLLAMA_HOST=127.0.0.1:11437"
Environment="OLLAMA_NO_CLOUD=1"
EOF
sudo systemctl daemon-reload
sudo systemctl restart ollama
OLLAMA_HOST=127.0.0.1:11437 ollama pull qwen2.5vl:3b
OLLAMA_HOST=127.0.0.1:11437 ollama pull qwen2.5:3b
```

Máy đã có trọng số ở ổ E có thể thêm dòng sau trong phần `[Service]`,
rồi khởi động lại dịch vụ; tài khoản dịch vụ cần quyền đọc thư mục:

```ini
Environment="OLLAMA_MODELS=/mnt/e/VLM-VAD/.runtime/models"
```

Đặt video của bạn vào `data/`, rồi chạy:

```bash
bash scripts/run_ubuntu.sh --video data/video_test.mp4
```

Hoặc chạy `bash scripts/run_ubuntu.sh` và nhấn Enter để tạo/dùng clip mẫu.
Script ưu tiên `.venv/bin/python` nếu có, sau đó dùng môi trường đã cài
ở `/opt/vlm-vad-venv`. Có thể chỉ định interpreter khác bằng biến
`VLM_VAD_PYTHON`.

Kiểm tra GPU bằng `nvidia-smi` và xem cột PROCESSOR trong `ollama ps`
ở cổng 11437 khi mô hình đang chạy. Nếu gặp lỗi kết nối, kiểm tra
`systemctl status ollama` và `journalctl -u ollama -n 50 --no-pager`.

Đã chạy thử trên Ubuntu WSL với RTX 5060 Ti: hai mô hình dùng GPU,
clip tổng hợp 12 giây hoàn tất cả mô tả và chấm điểm. Đây không phải
kết quả benchmark trên dữ liệu thực tế.
