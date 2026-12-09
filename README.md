# VLM-VAD · Nhóm Vision

**Repo nghiên cứu Python cho phát hiện bất thường trong video bằng Vision–Language Models.**

Mới bắt đầu? Đọc [CHAY_NHANH.md](CHAY_NHANH.md) để chạy bằng hai file `.cmd` trên máy đã chuẩn bị. Xem [VERIFICATION.md](VERIFICATION.md) để biết phần nào đã kiểm thử thực tế.

Dự án riêng của nhóm, tổ chức theo hướng thực nghiệm trong đề cương NCKH: cấu hình → sinh caption → chấm điểm theo thời gian → đánh giá AUC/AP → ablation. Chạy bằng CLI hoặc notebook, **không cần website, FastAPI hay trình duyệt**.

> Trạng thái: research scaffold v0.1. Có pipeline suy luận thật và kiểm thử kỹ thuật. Chưa tái lập kết quả LAVAD/VadCLIP trên toàn bộ benchmark; chưa khẳng định đóng góp mới hoặc kết quả SOTA.

## 1. Cài đặt

Python 3.10+ (đã thử với 3.12), Git. Tạo môi trường riêng:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev,plot]"
```

Trên Linux/Colab dùng `.venv/bin/python` thay cho `.venv\Scripts\python.exe`. Sau khi activate môi trường, có thể dùng `python` và lệnh `vlm-vad` trực tiếp. Mở thư mục repo bằng PyCharm và chọn interpreter `.venv/Scripts/python.exe`.

**Kiểm tra công cụ đánh giá, không cần model/dataset:**

```powershell
python -m vlm_vad sanity-check
python -m pytest -q
```

Random phải có AUC xấp xỉ 0.5; oracle phải có AUC/AP = 1. AP ngẫu nhiên phụ thuộc tỷ lệ nhãn dương, không mặc định luôn là 0.5.

## 2. Chạy ngay trên một video bằng Ollama

**Bản đã chuẩn bị trên máy này:** repo ở `E:\VLM-VAD`, Python ở `.venv\Scripts\python.exe`, runtime/model riêng ở `.runtime/`. Mở một PowerShell tại repo chạy `powershell -ExecutionPolicy Bypass -File scripts/start_ollama.ps1`, giữ cửa sổ đó; ở cửa sổ khác dùng `--config configs/portable.yaml` (cổng 11435). Bản ZIP/GitHub chỉ chứa mã nguồn, người tải cần tự cài model theo hướng dẫn bên dưới. `ExecutionPolicy Bypass` chỉ áp dụng cho tiến trình chạy script này.

Cài [Ollama](https://ollama.com/download), bật server và tải:

```text
ollama pull qwen2.5vl:3b
ollama pull qwen2.5:3b
```

```powershell
python scripts/infer_video.py --video data/my_video.mp4 --video-id my_video --config configs/local_ollama.yaml --output runs/my_first_run
```

Không có video? Tạo clip hình học **chỉ để smoke test**, rồi chạy AI thật:

```powershell
python scripts/make_smoke_video.py --output data/smoke.webm
python -m vlm_vad infer --video data/smoke.webm --video-id smoke --config configs/local_ollama.yaml --output runs/smoke
python -m vlm_vad plot --prediction runs/smoke/predictions/smoke.json --output runs/smoke/score.png
```

Không sinh điểm ngẫu nhiên để giả làm suy luận. Nếu model thiếu, mất kết nối hoặc trả JSON sai, chương trình báo lỗi và thoát với mã khác 0. Kết quả smoke test không phải độ chính xác trên dữ liệu thật.

## 3. Backend PyTorch/Hugging Face

Đây là nhánh để nghiên cứu trực tiếp với trọng số/model, phù hợp GPU hoặc Colab:

```powershell
pip install -e ".[hf,plot]"
python -m vlm_vad infer --video data/my_video.mp4 --config configs/qwen_hf.yaml --output runs/qwen_hf
```

Cấu hình dùng `Qwen/Qwen2.5-VL-3B-Instruct` và `Qwen/Qwen2.5-7B-Instruct`, lượng tử hóa 4-bit. Captioner và LLM được nạp theo từng giai đoạn để hạn chế bộ nhớ. GPU/CUDA, phiên bản PyTorch và bitsandbytes phải tương thích với máy. Backend này không được coi là đã kiểm chứng thực thi chỉ vì kiểm thử Ollama chạy thành công; xem `VERIFICATION.md`.

Tên revision `main` được phân giải thành commit Hugging Face trước khi chạy và ghi vào artifact. Khi báo cáo thực nghiệm, nên đặt revision bất biến trong YAML. Model vẫn có thể không hoàn toàn deterministic giữa phần cứng/kernel dù seed cố định.

## 4. Chạy một tập video

Tạo manifest từ video đã tải hợp lệ:

```powershell
python -m vlm_vad make-manifest --videos data/ucf/videos --split test --output data/ucf/test.csv
```

Định dạng:

```csv
video_id,video_path,label_path,split
video_001,videos/video_001.mp4,labels/video_001.npy,test
video_002,videos/video_002.mp4,labels/video_002.npy,test
```

Đường dẫn tương đối tính từ **thư mục chứa CSV**, không phải thư mục chạy lệnh. `video_id` phải duy nhất. Nhãn là mảng `.npy` 1 chiều 0/1 với đúng số khung hình của video, không chứa pickle.

```powershell
python scripts/run_experiment.py --manifest data/ucf/test.csv --config configs/local_ollama.yaml --output runs/ucf_local
```

Chạy tách giai đoạn:

```powershell
python scripts/run_experiment.py --manifest data/ucf/test.csv --config configs/local_ollama.yaml --output runs/ucf_local --stage caption
python scripts/run_experiment.py --manifest data/ucf/test.csv --config configs/local_ollama.yaml --output runs/ucf_local --stage score --resume
```

Khi bị ngắt, chạy lại cùng lệnh thêm `--resume`. Artifact được ghi sau mỗi đoạn. Nếu đổi cấu hình, model hoặc nội dung video, cache không tương thích bị từ chối. Dùng thư mục run mới cho thí nghiệm mới. Khóa `.running.lock` ngăn hai tiến trình ghi cùng run; nếu máy bị tắt đột ngột, chỉ xóa khóa sau khi xác nhận tiến trình cũ đã dừng.

Đổi LLM/prompt chấm điểm và tái sử dụng caption tương thích:

```powershell
python -m vlm_vad run --manifest data/ucf/test.csv --config configs/my_experiment.yaml --output runs/variant --captions-from runs/ucf_local
```

## 5. Đánh giá AUC/AP đúng mức khung hình

```powershell
python scripts/evaluate.py --manifest data/ucf/test.csv --predictions runs/ucf_local/predictions --output runs/ucf_local/metrics.json
python scripts/evaluate.py --manifest data/ucf/test.csv --predictions runs/ucf_local/predictions --output runs/ucf_local/metrics_raw.json --raw
```

- UCF-Crime: báo cáo ROC-AUC mức khung hình. XD-Violence: báo cáo Average Precision.
- Tính **global frame-level**: ghép tất cả frame trong manifest trước khi tính; không lấy trung bình AUC từng video.
- Không âm thầm bỏ video thiếu điểm/nhãn. Sai độ dài, nhãn không nhị phân, NaN, điểm ngoài [0,1] đều gây lỗi.
- Video chỉ có một lớp vẫn tham gia phép đo toàn tập; chỉ bỏ riêng phép tính AUC từng video đó.
- Điểm đoạn được ánh xạ theo `frame_index / FPS` vào khoảng `[start,end)`. Cần video FPS cố định và nhãn tương ứng; không tự khẳng định căn chỉnh được video VFR.
- `metrics.json` ghi danh sách video, SHA256 nhãn/điểm và fingerprint tập đánh giá để kiểm tra các bảng so sánh.
- Manifest là phạm vi đánh giá do nhóm cung cấp. Code không tự biết bạn đã tải đủ 290 video test UCF-Crime hay chưa.

`scripts/prepare_ucf_labels.py` chuyển các dòng `video category start end ...` thành `.npy`. **Phải chỉ rõ quy ước chỉ số**, đối chiếu với mã đánh giá chính thức trước khi báo cáo:

```powershell
python scripts/prepare_ucf_labels.py --manifest data/ucf/test.csv --annotations data/ucf/Temporal_Anomaly_Annotation_for_Testing_Videos.txt --indexing one-based-inclusive --labels-dir data/ucf/labels --output-manifest data/ucf/test_labeled.csv
```

Lệnh trên minh họa cách chọn một quy ước; không khẳng định mọi bản file nhãn đều dùng one-based-inclusive. Các lựa chọn khác: `zero-based-inclusive`, `zero-based-half-open`. Nhãn chuẩn XD-Violence có thể được chuyển sang `.npy` cùng hợp đồng dữ liệu; chưa có parser file gốc XD trong bản này.

## 6. Ablation

```powershell
python scripts/ablation.py --config configs/local_ollama.yaml --manifest data/dev.csv --output runs/ablation
# Xem YAML được tạo; chỉ khi muốn chạy thật:
python scripts/ablation.py --config configs/local_ollama.yaml --manifest data/dev.csv --output runs/ablation --execute
```

Năm cấu hình: generic prompt → taxonomy → thêm ngữ cảnh → thêm làm mịn → tăng số ảnh. Mỗi bước lưu kết quả riêng. Caption được tái sử dụng giữa các cấu hình có cùng phần nhìn; vì vậy thời gian chạy variant có cache là **chi phí tăng thêm**, không phải tổng chi phí end-to-end độc lập. Chưa có số liệu benchmark điền sẵn.

```powershell
python scripts/compare_results.py runs/a/metrics.json runs/b/metrics.json --regime training-free --output runs/comparison.csv
```

Script từ chối so sánh các tập nhãn khác nhau. `--regime` là khai báo của người làm thí nghiệm, không phải tự phát hiện chế độ. Không gộp weakly-supervised với training-free để kết luận phương pháp nào tốt hơn. Không chọn prompt, smoothing hoặc model bằng nhãn test.

## 7. Quan hệ với đề cương của cô

| Hạng mục | Trong repo này |
|---|---|
| Bộ đánh giá AUC/AP, random/oracle | Đã triển khai |
| Tái lập VadCLIP bằng đặc trưng CLIP | Hướng dẫn dùng repo tác giả; không mạo nhận đã tái lập |
| Tái lập LAVAD bằng dữ liệu trung gian | Hướng dẫn quy trình tác giả; không tự đoán schema artifact |
| Phát triển pipeline mô hình nhỏ, caption cụm ảnh, prompt 13 lớp, smoothing | Đã triển khai thành mã riêng |
| Ablation và lưu cấu hình/kết quả | Đã triển khai |
| Kết hợp nhãn giả, audio-visual | Chưa triển khai; để nhánh nghiên cứu sau |

Xem `docs/BASELINES.md` để chạy baseline đúng nguồn và `docs/EXPERIMENTS.md` để tổ chức thực nghiệm. Pipeline hiện tại lấy cảm hứng từ LAVAD, **không phải bản tái lập đầy đủ**: chưa có làm sạch caption và tinh chỉnh điểm bằng ImageBind như tác giả. Không đặt tên kết quả là “LAVAD 80.28%” khi chưa thực nghiệm.

## 8. Cấu trúc repo

```text
vlm_vad/
  backends.py       Ollama / OpenAI-compatible / PyTorch HF
  pipeline.py       caption → temporal scoring → smoothing
  video.py          lấy mẫu khung hình thật
  metrics.py        frame alignment, AUC/AP, temporal events
  evaluation.py     đánh giá cả manifest, xuất đồ thị
  prompts/          prompt được version control
configs/            cấu hình model và phương pháp
scripts/            entrypoint thực nghiệm, nhãn, ablation, so sánh
tests/              kiểm thử độc lập với model/dataset lớn
notebooks/          bắt đầu trên Colab
docs/               baseline, giao thức thực nghiệm, giới hạn
data/               dữ liệu cá nhân (không lên Git)
runs/               caption/score/figure/log (không lên Git)
```

Mỗi run có `run.json` (config, model digest/revision, git commit, trạng thái, thời gian), `captions/*.json`, `scores/*.json`, `predictions/*.json`, `*.csv`, `*.npy`, `*.raw.npy`. Chỉ tự đánh giá khi có nhãn thật do người dùng cung cấp.

## 9. Đưa lên GitHub

Mã nguồn dự án độc lập, không sao chép mã mô hình của repo tác giả. `.gitignore` loại môi trường, video, checkpoint, dữ liệu, kết quả và secrets. MIT áp dụng cho mã do dự án viết; model/dataset/thư viện có điều kiện riêng.

```text
git init -b main
git add .
git status
git commit -m "Initial VLM-VAD research pipeline"
git remote add origin <URL_REPO_CUA_NHOM>
git push -u origin main
```

Kiểm tra danh sách file trước commit/push. Chưa có remote và chưa đẩy lên GitHub khi chưa chỉ định repo. Không đưa video bạo lực thật hoặc dữ liệu không có quyền phân phối lên repo.

## Nguồn tham khảo

- [Đề cương NCKH của nhóm](https://docs.google.com/document/d/1SNYo3ucxi7CAIBIFQHCN9CzX6eVhK51Z/edit)
- [LAVAD — CVPR 2024](https://github.com/lucazanella/lavad)
- [VadCLIP — AAAI 2024](https://github.com/nwpu-zxr/VadCLIP)
- [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)
- [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
- [Ollama model library](https://ollama.com/library/qwen2.5vl)

BibTeX nguồn nền tảng ở `references.bib`. Hãy thay tên nhóm/tác giả dự án theo thành viên thực tế trước khi phát hành.
