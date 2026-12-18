# RegNetY-4.0GF: đặc tả tự viết PyTorch, from scratch

Kiểm tra nguồn ngày 17/12/2026; chỉ nghiên cứu, không train. Mục tiêu 224px/100 epoch/30 lớp; kiến trúc theo pycls gốc, recipe dự án phải ghi riêng với recipe ImageNet.

## 1. Cấu hình chốt và checksum kiến trúc

Nguồn: [YAML Y-4.0GF](https://raw.githubusercontent.com/facebookresearch/pycls/main/configs/dds_baselines/regnety/RegNetY-4.0GF_dds_8gpu.yaml), [generator pycls](https://raw.githubusercontent.com/facebookresearch/pycls/main/pycls/models/regnet.py).
`depth=22, w0=96, wa=31.41, wm=2.24, group_width=64, bottleneck_multiplier=1, se_ratio=0.25, stem_width=32`.
Depth là số residual block, không đếm từng conv; bottleneck multiplier của code bằng nghịch đảo bottleneck ratio trong paper, nhưng model này cả hai đều bằng 1.

| Thành phần | Số block | Output channels | Bottleneck channels | Group width / số groups | Output H×W |
|---|---:|---:|---:|---|---|
| Stem | — | 32 | — | — | 112×112 |
| Stage 1 | 2 | 128 | 128 | 64 / 2 | 56×56 |
| Stage 2 | 6 | 192 | 192 | 64 / 3 | 28×28 |
| Stage 3 | 12 | 512 | 512 | 64 / 8 | 14×14 |
| Stage 4 | 2 | 1088 | 1088 | 64 / 17 | 7×7 |
| Head | — | K logits | — | GAP → Linear(1088,K) | 1×1 → vector |

Tái tạo: với j=0…21, u_j=w0+wa·j; k_j=round(log(u_j/w0)/log(wm)); v_j=8·round(w0·wm^k_j/8).
Gom các v liên tiếp bằng nhau: widths trước group compatibility `[96,216,480,1080]`, depths `[2,6,12,2]`; tiếp tục round bottleneck width tới bội group64 → **[128,192,512,1088]**. Không dừng ở bước lượng tử bội8. Đây là tính toán trực tiếp theo generator/adjust_block_compatibility đã đọc.
[Paper Fig.16](https://arxiv.org/pdf/2003.13678): ~20,6M params, ~4,0GF tại224/ImageNet1000 lớp; top-1 error20,6±0,08% không phải kết quả kỳ vọng trên rác.
Tự cộng công thức Conv/BN/SE/FC: **20.646.656 params với K1000; 19.590.326 với K30**, chênh `(1088+1)×970=1.056.330`; gồm BN affine và SE/FC bias, không gồm running buffers. Chưa dựng/chạy model để xác nhận độc lập.
Theo quy ước đếm pycls (Conv/Linear multiply-adds và bias, bỏ BN/activation/pooling/multiply gate): ~3,9733G/K1000; ~3,9722G/K30. Paper gọi 1 multiply-add là 1 flop; công cụ đếm multiply và add riêng có thể báo gần8G. [Hàm complexity](https://raw.githubusercontent.com/facebookresearch/pycls/main/pycls/models/blocks.py).

## 2. Stem, Y block, SE, head và init

[AnyNet](https://raw.githubusercontent.com/facebookresearch/pycls/main/pycls/models/anynet.py): stem Conv3×3(3→32,stride2,padding1,bias=False) → BN → ReLU; **không maxpool**.
X transform: Conv1×1(cin→cb) → BN → ReLU → Conv3×3(cb→cb,groups=cb/64,padding1,stride=s) → BN → ReLU → Conv1×1(cb→cout) → BN.
Y transform chèn **SE sau ReLU của grouped3×3 và trước conv1×1 cuối**. Residual cộng shortcut rồi ReLU; conv cuối/shortcut không có activation trước phép cộng.
Block đầu mỗi stage có s=2, các block sau s=1. Shortcut dùng Conv1×1(cin→cout,stride=s,bias=False)+BN nếu s≠1 hoặc cin≠cout; còn lại identity. Stride đặt ở **grouped3×3**, không conv1×1 đầu.
SE: GAP → Conv1×1(cb→cs,bias=True) → ReLU → Conv1×1(cs→cb,bias=True) → sigmoid; nhân gate lên feature cb. **cs=round(0,25×cin của block)**, không mặc định cb/4; không BN trong SE. [SE implementation](https://raw.githubusercontent.com/facebookresearch/pycls/main/pycls/models/blocks.py).
SE cs block đầu / các block sau theo stage: **8/32, 32/48, 48/128, 128/272**. Ví dụ đầu stage1 cin32 nên cs8 dù cout128.
Head: GAP, flatten, FC có bias, xuất logits; không thêm softmax trong model, dropout, extra head conv hay stochastic depth. BN eps1e-5, momentum0,1; activation ReLU inplace.
Init pycls: mọi Conv weight Normal(0,sqrt(2/(kH·kW·cout))), **không chia fan_out cho groups**; BN gamma1/beta0 (`ZERO_INIT_FINAL_GAMMA=False`); FC Normal(0,0,01), bias0. Conv bias trong SE giữ khởi tạo mặc định Conv2d (hàm init không reset chúng). [blocks/init](https://raw.githubusercontent.com/facebookresearch/pycls/main/pycls/models/blocks.py), [defaults](https://raw.githubusercontent.com/facebookresearch/pycls/main/pycls/core/config.py).

## 3. Đối chiếu implementation

| Mục | pycls | timm regnety_040 | torchvision |
|---|---|---|---|
| Nguồn tham chiếu | Repo tác giả, ưu tiên cho spec này | Cấu hình đúng Y4GF nêu trên | Không có factory Y4GF trong danh sách models đã đọc; có Y3.2GF, không thay thế tương đương |
| SE / stride | Như mục2 | Cùng cin-based SE, stride grouped3×3 | Cùng cơ chế trong BottleneckTransform |
| Width compatibility | nearest-multiple rounding | Mặc định theo pycls | `_make_divisible` có ngưỡng tránh giảm >10%; với cấu hình Y4GF vẫn ra cùng widths |
| Conv init | fan_out=k²·cout | fan_out=k²·cout/**groups**; reset conv bias0 | fan_out=k²·cout; không reset SE conv bias trong vòng init |
| BN cuối residual | gamma1 mặc định | **zero_init_last=True** mặc định → gamma0 | gamma1 |

Đã đọc [timm regnet.py](https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/timm/models/regnet.py) và [torchvision regnet.py](https://raw.githubusercontent.com/pytorch/vision/main/torchvision/models/regnet.py). Muốn khớp tác giả: theo pycls; chỉ đặt timm zero_init_last=False vẫn chưa khớp conv init. pycls loader dùng BGR; timm ghi đã đảo stem pretrained sang RGB. From scratch có thể dùng RGB nhất quán với normalize của dự án; không cần đảo weights khi không load pretrained. [pycls ImageNet loader](https://raw.githubusercontent.com/facebookresearch/pycls/main/pycls/datasets/imagenet.py).

## 4. Recipe ORIGINAL100 và khác biệt dự án

YAML gốc và defaults/optimizer đã đọc cho các giá trị sau; main hiện tại đã phát triển thêm, không mặc định mọi tính năng mới là recipe lịch sử2020.

| Thành phần | ORIGINAL100 / nguồn | Recipe dự án theo brief |
|---|---|---|
| Optimizer | SGD, momentum0,9, Nesterov=True, dampening0 | AdamW |
| LR / WD | 0,4 / 5e-5; WD mặc định cả BN và bias | 1e-3 / 0,05; recipe hiện có loại BN/bias khỏi decay |
| Batch | 512 tổng trên8 GPU, 64/GPU | 128 tổng |
| Epoch / scheduler | 100, cosine; minimum LR factor0 | 100 mục tiêu; warmup+cosine của dự án |
| Warmup | 5 epoch; factor0,1 nhân LR cosine theo thời gian | Warmup5 của recipe hiện có, ramp theo update |
| Loss / enhancements | Cross-entropy; smoothing0, mixup0, cutmix0 theo defaults, không training enhancements theo paper§5 | smoothing0,1; class weighting và augmentation riêng |
| EMA | Paper/YAML ORIGINAL100 không xác nhận EMA; không gán EMA mới của main cho paper | EMA0,998 |
| Input / eval | Train224; test resize cạnh ngắn256 rồi center-crop224 | Train/eval224; preprocessing riêng |

Nguồn recipe: [YAML](https://raw.githubusercontent.com/facebookresearch/pycls/main/configs/dds_baselines/regnety/RegNetY-4.0GF_dds_8gpu.yaml), [defaults](https://raw.githubusercontent.com/facebookresearch/pycls/main/pycls/core/config.py), [optimizer](https://raw.githubusercontent.com/facebookresearch/pycls/main/pycls/core/optimizer.py), [ImageNet transforms call site](https://raw.githubusercontent.com/facebookresearch/pycls/main/pycls/datasets/imagenet.py). Loader có random-sized-crop, flip0,5, PCA lighting std0,1; chuẩn hóa ImageNet, không phải TrivialAugmentWide/erasing của dự án. Không lấy recipe pretrained timm/torchvision hiện đại thay cho ORIGINAL100.
Paper Appendix C: LR0,1 tham chiếu batch128; tăng batch dùng linear scaling và warmup5 → YAML0,4 ở batch512. Đây là bằng chứng cho **SGD**; không suy ra AdamW phải dùng0,1 khi B128.
**AdamW có bắt buộc đổi LR/WD không? Không có nguồn** trong paper/config/code đã đọc cho cặp AdamW tối ưu của RegNetY4GF trên WasteWise. Không chuyển WD5e-5 của SGD sang AdamW như hai hệ số tương đương. Giữ AdamW1e-3/WD0,05 để đối chiếu kiến trúc là lựa chọn kiểm soát thí nghiệm của dự án, chưa có bằng chứng đây là recipe tốt nhất; nếu dùng phải gọi “kiến trúc gốc + recipe dự án”, không gọi tái lập accuracy paper.

## 5. Mã đối chiếu Y block

Viết lại ngắn theo thứ tự phép toán trong `BottleneckTransform`, `ResBottleneckBlock` và `SE` của pycls (MIT); đây là mã tham khảo trong tài liệu, chưa chạy. `nn`/`torch` là PyTorch; init cần áp dụng riêng theo mục2, không dùng mặc định lớp dưới để kết luận đã khớp init.

```python
class YBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        cb, cs = cout, round(cin / 4)  # bottleneck multiplier = 1
        def unit(a, b, k, s=1, groups=1, relu=True):
            layers = [nn.Conv2d(a, b, k, s, k // 2, groups=groups, bias=False),
                      nn.BatchNorm2d(b, eps=1e-5, momentum=0.1)]
            return nn.Sequential(*(layers + ([nn.ReLU(inplace=True)] if relu else [])))
        self.pre = nn.Sequential(unit(cin, cb, 1), unit(cb, cb, 3, stride, cb // 64))
        self.gate = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(cb, cs, 1),
                                  nn.ReLU(inplace=True), nn.Conv2d(cs, cb, 1), nn.Sigmoid())
        self.post = unit(cb, cout, 1, relu=False)
        self.skip = (unit(cin, cout, 1, stride, relu=False)
                     if stride != 1 or cin != cout else nn.Identity())
    def forward(self, x):
        z = self.pre(x)
        z = self.post(z * self.gate(z))
        return torch.relu(z + self.skip(x))
```

## 6. URL nguồn đã mở và đọc

- Paper, Fig.16/§5/Appendix C–D: https://arxiv.org/pdf/2003.13678
- YAML: https://raw.githubusercontent.com/facebookresearch/pycls/main/configs/dds_baselines/regnety/RegNetY-4.0GF_dds_8gpu.yaml
- Generator: https://raw.githubusercontent.com/facebookresearch/pycls/main/pycls/models/regnet.py
- Stem/block/head: https://raw.githubusercontent.com/facebookresearch/pycls/main/pycls/models/anynet.py
- SE/init/complexity: https://raw.githubusercontent.com/facebookresearch/pycls/main/pycls/models/blocks.py
- Defaults: https://raw.githubusercontent.com/facebookresearch/pycls/main/pycls/core/config.py
- Optimizer/warmup: https://raw.githubusercontent.com/facebookresearch/pycls/main/pycls/core/optimizer.py
- ImageNet loader: https://raw.githubusercontent.com/facebookresearch/pycls/main/pycls/datasets/imagenet.py
- timm: https://raw.githubusercontent.com/huggingface/pytorch-image-models/main/timm/models/regnet.py
- torchvision: https://raw.githubusercontent.com/pytorch/vision/main/torchvision/models/regnet.py
Các SHA main được truy vấn khi đọc: pycls `5719de641657c251f807c20a1fcf8ef6f4b60144`; timm `9d5ab134a088c19fe9cc93a92168b97ae9649d4c`; vision `4174d08e42fb04453a373a1208bb086913347adf`. Đã mở thêm URL raw pin SHA cho blocks.py pycls và regnet.py timm để kiểm tra init/config; các main URL có thể đổi về sau. Không khẳng định tái lập thực nghiệm; checksum trên là tính công thức, mã chưa train/chạy forward.

## Kiểm tra độc lập (Claude, 2026-12-17)

Đã dựng RegNetY-4.0GF từ chính đặc tả này (khối Y, SE cs = round(cin/4), stride ở conv 3×3 group, stem 3×3 không maxpool). Kết quả: widths `[128, 192, 512, 1088]`, depths `[2, 6, 12, 2]`; **20.646.656 tham số với 1000 lớp** và **19.590.326 với 30 lớp**, khớp từng chữ số với con số tự cộng trong mục 1, và khớp ~20,6M của bài gốc. Forward ra đúng `(N, 30)`. Đã cài vào generator (`WASTE30_MODELS=regnety4gf`); đo trên RTX 3050 (batch 24, AMP): 1,16× thời gian bước và 1,90 GB so với 1,53 GB của ResNet-50. Chưa train nên chưa có độ chính xác.
