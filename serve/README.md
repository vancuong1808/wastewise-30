# Web demo local: phân loại rác 15 nhóm bằng SE-ResNeXt-50-D

Trang web chạy hoàn toàn trên máy bạn (không gửi ảnh ra ngoài). Backend FastAPI nạp checkpoint SE-ResNeXt-50-D (train từ đầu trên `waste30-v2r3w`) và trả top-3 nhóm kèm xác suất.

## Chạy

```
# 1. Cài thêm 3 gói (ngoài requirements.txt)
pip install -r serve/requirements-serve.txt

# 2. Đặt checkpoint (không có trong git, ~103 MB). Mặc định config trỏ tới
#    E:/cnntention-data/serve-models/se-resnext50-d-seed42.pt ; sửa "checkpoints" trong serve/config.json nếu để chỗ khác.

# 3. Chạy
python serve/app.py                  # http://127.0.0.1:8000
python serve/app.py --host 0.0.0.0   # mở cho điện thoại cùng Wi-Fi: http://<IP-máy>:8000
```

Trang chính: `/` · API: `POST /predict` (form-data `file`) · `GET /health` · `GET /labels` · tài liệu API tự động: `/docs`.

## Tiền xử lý (phải giống lúc huấn luyện)

Mã: `serve/inference.py`, lấy từ cell nạp dữ liệu và cell biến đổi trong `training/waste30-clean-resnet.ipynb`:

1. mở ảnh, chuyển RGB (áp dụng thêm xoay theo EXIF cho ảnh chụp điện thoại);
2. nếu không phải 256×256: đổi tỷ lệ sao cho **cạnh ngắn = 256** (bicubic, giữ tỷ lệ), cắt giữa 256×256;
3. `CenterCrop(224)` → chia 255 → chuẩn hóa mean/std lưu trong checkpoint.

## Kiểm tra tái lập

```
python serve/evaluate.py --split test --saved-predictions results/arch-15c-v2r3w/se-resnext50-d/seed42/predictions-resnext50_32x4d_arch-seed42.csv
python serve/evaluate.py --split val      # chọn ngưỡng "không chắc chắn" trên val, không dùng test
python -m unittest serve/test_serve.py    # test tiền xử lý và lỗi API, không cần checkpoint
```

Kết quả đã đo xem ở mục "Kết quả kiểm tra" bên dưới.

## Giới hạn

- Mô hình chỉ biết 15 nhóm và luôn đoán một nhóm, kể cả ảnh không phải rác. Ngưỡng `min_confidence` trong `serve/config.json` chỉ giúp báo "không chắc chắn", không phát hiện được vật lạ.
- Độ chính xác khoảng 85% trên tập test cố định; ảnh ngoài đời thấp hơn ảnh studio. `tea_bags` và `glass_bottles` dễ nhầm nhất.
- Dữ liệu huấn luyện có nguồn phi thương mại (RealWaste CC BY-NC-SA, ODbL…): chỉ dùng cho nghiên cứu, học tập. Xem `SOURCES_AND_LICENSES.md` trên Kaggle `cunity/waste30-v2r3w`.
- Chạy CPU: khoảng 0,1 giây mỗi ảnh (4 luồng, đo trên máy huấn luyện).

## Kết quả kiểm tra (checkpoint seed 42, CPU)

| Kiểm tra | Kết quả |
|---|---|
| Tập test 1.181 ảnh qua pipeline web | accuracy **85,35%** (default 88,87%, real_world 81,69%), khớp số báo cáo; 100% dự đoán trùng với lúc huấn luyện, lệch xác suất tối đa 0,0036 (khác biệt số học CPU/GPU) |
| Tập val 1.193 ảnh | accuracy 85,92% |
| Ngưỡng "không chắc chắn" `min_confidence = 0.5` (chọn trên val) | val: giữ lại 90,1% ảnh, đúng 90,9% trong số đó; test (chỉ để báo cáo): giữ 90,9%, đúng 89,9% |
| Unit test (`serve/test_serve.py`) | 5 test qua |

Ngưỡng 0,5 chỉ là một lựa chọn cân bằng giữa số ảnh bị từ chối và độ chính xác; muốn chắc hơn thì tăng (0,7 → giữ 79,7% ảnh val, đúng 95,4%).
