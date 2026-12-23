# Giải thích Kiến trúc: Từ ResNet-18 đến SE-ResNeXt-50-D (32×4d)

Tài liệu này dành cho nhóm đồ án WasteWise-30 (bộ 15 nhãn `v2r3w`, huấn luyện **từ đầu / from scratch**, không dùng pretrained weights). Toàn bộ số tham số và kích thước tensor được **đo trực tiếp từ code trên CPU** với đầu vào `(1, 3, 224, 224)` và `num_classes=15` (`training/arch/`).

---

## 0. Bức tranh tổng quan lộ trình

```mermaid
flowchart LR
    R18["ResNet-18\n11.18M (BasicBlock 2-2-2-2)"] --> R34["ResNet-34\n21.29M (BasicBlock 3-4-6-3)"]
    R34 --> R50["ResNet-50\n23.54M (Bottleneck 1x1-3x3-1x1)"]
    R50 --> R50D["ResNet-50-D\n23.56M (Stem 3x3 + AvgPool shortcut)"]
    R50D --> SE["SE-ResNet-50(-D)\n26.07M / 26.09M (Channel Attention)"]
    R50 --> RXT["ResNeXt-50 (32x4d)\n23.01M (Grouped Conv 32 nhánh)"]
    SE --> FINAL["SE-ResNeXt-50-D (32x4d)\n25.56M (KIẾN TRÚC CHỐT)"]
    RXT --> FINAL
```

| Giai đoạn | Model trong code | Cờ `arch` | Tham số (15 lớp) | Tham số (1.000 lớp) | Điểm mới cốt lõi |
| --- | --- | --- | ---: | ---: | --- |
| 1 | `resnet18` | `()` | `11,184,207` (11.18M) | `11,689,512` (11.69M) | BasicBlock + skip connection |
| 2 | `resnet34` | `()` | `21,292,367` (21.29M) | `21,797,672` (21.80M) | Tăng chiều sâu: `(3, 4, 6, 3)` |
| 3 | `resnet50` | `()` | `23,538,767` (23.54M) | `25,557,032` (25.56M) | Bottleneck `1×1 → 3×3 → 1×1` |
| 4 | `resnet50` | `("d",)` | `23,557,999` (23.56M) | `25,576,264` (25.58M) | Stem 3 conv `3×3` + `AvgPool2d` ở shortcut |
| 5 | `resnet50` | `("se",)` | `26,069,759` (26.07M) | `28,088,024` (28.09M) | Squeeze-and-Excitation (`r=16`) |
| 6 | `resnext50_32x4d_arch` | `()` | `23,010,639` (23.01M) | `25,028,904` (25.03M) | Grouped conv `groups=32, width=4` |
| 7 | `resnext50_32x4d_arch` | `("d", "se")` | **`25,560,863` (25.56M)** | **`27,579,128` (27.58M)** | Kết hợp D + SE + ResNeXt 32×4d |

*(Tham khảo bổ sung đã thử: `SE-ResNet-50-D` = 26.09M, `Res2Net-50 26w 4s` = 23.68M, `ResNet-101-D` = 42.55M ở 15 lớp.)*

**Cách đếm tên mạng:** ResNet-18 = `1 conv stem + 8×2 conv + 1 FC`; ResNet-34 = `1 + 16×2 + 1`; ResNet-50 = `1 + 16×3 + 1`. Không tính BN, activation hay conv ở projection shortcut theo quy ước tên này ([ResNet, Bảng 1](https://arxiv.org/pdf/1512.03385)). Bản thêm deep stem/SE vẫn giữ tên họ “50”; đó không phải tổng mọi lớp có tham số trong code.

---

## 1. Lộ trình chi tiết từng giai đoạn

### 1.1. ResNet-18 — Nền móng Residual Learning (`BasicBlock`)

**Điểm khác biệt / Động lực:** Khi xếp chồng nhiều lớp conv thuần túy, mạng sâu hơn lại khó tối ưu hơn (hiện tượng *degradation* — sai số ngay cả trên tập train tăng, không phải overfitting; He et al., 2016, arXiv:1512.03385).

**Sơ đồ khối `BasicBlock`** (`training/arch/resnet_parts.py:72-89`):
```text
x ──┬── Conv3x3 → BN → ReLU → Conv3x3 → BN ──┐
    │                                         (+) → ReLU → y
    └── shortcut (Identity hoặc 1x1+BN) ──────┘
```

**Công thức toán:**
$$y = \text{ReLU}\bigl(\mathcal{F}(x, \{W_i\}) + x\bigr)$$
Với shortcut identity **và không có ReLU sau phép cộng**, đạo hàm qua chuỗi block có dạng sau (Identity Mappings, Mục 2, công thức 4–5):
$$\frac{\partial \mathcal{L}}{\partial x_l} = \frac{\partial \mathcal{L}}{\partial x_L} \left(1 + \frac{\partial}{\partial x_l}\sum_{i=l}^{L-1} \mathcal{F}(x_i)\right)$$
**Điều kiện quan trọng:** code repo dùng *post-activation*: có ReLU sau phép cộng. Với block giữ nguyên shape, Jacobian đúng là $J=\operatorname{diag}(\mathbf{1}_{x+\mathcal F(x)>0})(I+J_{\mathcal F})$ (ngoài điểm gãy của ReLU). Shortcut giúp tối ưu nhưng không bảo đảm mọi gradient luôn khác 0. Khi shortcut là projection $P$, thay $I$ bằng $J_P$. Không áp nguyên công thức pre-activation cho cả mạng này. [Identity Mappings, Mục 2 và 4](https://arxiv.org/pdf/1603.05027).

**Ví dụ đời thường:** Thay vì bắt một họa sĩ vẽ lại toàn bộ bức chân dung từ tờ giấy trắng (`H(x)`), ta đưa sẵn bức phác thảo (`x`) và chỉ nhờ họa sĩ **vẽ thêm phần cần chỉnh sửa** (`F(x)`). Nếu ảnh đã ổn, họa sĩ chỉ cần không vẽ thêm gì (`F(x) = 0`) là xong.

**Bảng kích thước tensor & tham số (15 lớp, input `224×224`):**

| Giai đoạn | Kích thước đầu ra | Tham số |
| --- | --- | ---: |
| `stem` (`7×7 s2 + BN + ReLU + MaxPool 3×3 s2`) | `(1, 64, 56, 56)` | `9,536` |
| `layer1` (2 BasicBlock, 64 kênh) | `(1, 64, 56, 56)` | `147,968` |
| `layer2` (2 BasicBlock, 128 kênh) | `(1, 128, 28, 28)` | `525,568` |
| `layer3` (2 BasicBlock, 256 kênh) | `(1, 256, 14, 14)` | `2,099,712` |
| `layer4` (2 BasicBlock, 512 kênh) | `(1, 512, 7, 7)` | `8,393,728` |
| `pool` (AdaptiveAvgPool2d `1×1`) → `flatten` | `(1, 512)` | `0` |
| `fc` (`512 → 15`) | `(1, 15)` | `7,695` |
| **Tổng** | | **`11,184,207`** |

---

### 1.2. ResNet-34 — Đào sâu bằng cùng `BasicBlock`

**Điểm khác biệt so với ResNet-18:** Giữ nguyên cấu trúc `BasicBlock`, nhưng tăng số block mỗi stage từ `(2, 2, 2, 2)` lên `(3, 4, 6, 3)` (`training/arch/__init__.py:15-16`). Tầng giữa (`layer3`) tăng từ 2 lên 6 block, giúp mạng học đặc trưng mức trung–cao phong phú hơn.

**Ví dụ đời thường:** Cùng một đội thợ sửa ảnh, thay vì 8 lượt chỉnh sửa, ta tăng lên 16 lượt (chủ yếu ở khâu tinh chỉnh chi tiết hình dáng vật thể).

**Bảng kích thước tensor & tham số (15 lớp):**

| Giai đoạn | Kích thước đầu ra | Tham số |
| --- | --- | ---: |
| `stem` | `(1, 64, 56, 56)` | `9,536` |
| `layer1` (3 BasicBlock, 64 kênh) | `(1, 64, 56, 56)` | `221,952` |
| `layer2` (4 BasicBlock, 128 kênh) | `(1, 128, 28, 28)` | `1,116,416` |
| `layer3` (6 BasicBlock, 256 kênh) | `(1, 256, 14, 14)` | `6,822,400` |
| `layer4` (3 BasicBlock, 512 kênh) | `(1, 512, 7, 7)` | `13,114,368` |
| `pool` → `fc` (`512 → 15`) | `(1, 15)` | `7,695` |
| **Tổng** | | **`21,292,367`** |

*(Ghi chú: Tham số tăng gần gấp đôi so với ResNet-18 nhưng vẫn dùng 512 kênh ở đầu ra.)*

---

### 1.3. ResNet-50 — Thiết kế `Bottleneck` (`1×1 → 3×3 → 1×1`)

**Điểm khác biệt so với ResNet-34:** Thay `BasicBlock` (hai conv `3×3`) bằng `Bottleneck` (3 conv: `1×1` nén kênh → `3×3` lọc không gian → `1×1` mở rộng kênh `×4`; `training/arch/resnet_parts.py:92-115`).

**Sơ đồ `Bottleneck` giữ nguyên shape** (block chuyển stage có input/shortcut khác):
```text
x (4C kênh) ──┬── Conv1x1 (C) → BN → ReLU
              │   → Conv3x3 (C) → BN → ReLU
              │   → Conv1x1 (4C) → BN ───────────┐
              │                                  (+) → ReLU → y (4C kênh)
              └── shortcut (Identity / 1x1+BN) ──┘
```

**Vì sao `Bottleneck` giảm mạnh tham số?**
Với đầu vào và đầu ra `256` kênh (`C = 64, 4C = 256`):
- Nếu dùng 2 conv `3×3` trực tiếp trên 256 kênh: $2 \times (3 \times 3 \times 256 \times 256) = 1{,}179{,}648$ tham số.
- Nếu dùng `Bottleneck` (`256 → 64 → 64 → 256`):
  $$(1 \times 1 \times 256 \times 64) + (3 \times 3 \times 64 \times 64) + (1 \times 1 \times 64 \times 256) = 16{,}384 + 36{,}864 + 16{,}384 = 69{,}632$$
Tỷ lệ ở **ví dụ conv-only này** là `1,179,648 / 69,632 ≈ 16.94`; bỏ qua BN và shortcut. Không suy ra cả mạng nhẹ/nhanh hơn 17 lần hay hai block có năng lực biểu diễn giống nhau. ResNet-50 trong repo có `2048` kênh đầu ra và **23.54M** tham số; ResNet-34 có **21.29M**.

**Ví dụ đời thường:** Trước khi đem tài liệu dày 256 trang đi phân tích chi tiết (`3×3`), ta tóm tắt nó còn 64 trang trọng tâm (`1×1`), phân tích kỹ trên bản rút gọn, rồi trình bày lại đầy đủ theo khung 256 trang (`1×1`).

**Bảng kích thước tensor & tham số (15 lớp):**

| Giai đoạn | Kích thước đầu ra | Tham số |
| --- | --- | ---: |
| `stem` | `(1, 64, 56, 56)` | `9,536` |
| `layer1` (3 Bottleneck, out 256) | `(1, 256, 56, 56)` | `215,808` |
| `layer2` (4 Bottleneck, out 512) | `(1, 512, 28, 28)` | `1,219,584` |
| `layer3` (6 Bottleneck, out 1024) | `(1, 1024, 14, 14)` | `7,098,368` |
| `layer4` (3 Bottleneck, out 2048) | `(1, 2048, 7, 7)` | `14,964,736` |
| `pool` → `fc` (`2048 → 15`) | `(1, 15)` | `30,735` |
| **Tổng** | | **`23,538,767`** |

---

### 1.4. ResNet-50-D — Hai tinh chỉnh ít tốn kém từ *Bag of Tricks* (ResNet-C + ResNet-D)

**Điểm khác biệt so với ResNet-50 trong repo:** bật `arch=("d",)` thêm C-stem và D-shortcut. Baseline repo **đã đặt stride=2 ở conv3×3**, tương ứng ResNet-B; ResNet gốc đặt stride ở conv1×1. B/C là các tweak được bài *Bag of Tricks* tổng hợp; D là tweak bài đó đề xuất. [Mục 4.2, Hình 2](https://arxiv.org/pdf/1812.01187).
1. **ResNet-C (Stem):** Thay conv `7×7 s2` bằng `3×3: 3→32 s2 → 32→32 s1 → 32→64 s1`, mỗi conv có BN/ReLU. **Không cùng vùng nhìn hình học:** trước MaxPool, chuỗi này có RF `3→7→11`, so với `7` của stem cũ (bỏ qua BN). Dùng $r_l=r_{l-1}+(k_l-1)j_{l-1}$, $j_l=j_{l-1}s_l$, bắt đầu `r=j=1`. Ba conv3×3 chỉ cho RF7 khi tất cả stride1.
2. **ResNet-D (Shortcut khi downsample):** Ở block đầu của `layer2/3/4` (`stride=2`), bản gốc dùng `Conv1×1(stride=2)` trên đường shortcut, tức là **bỏ qua 3/4 số pixel** trên lưới feature map. Bản D chèn `AvgPool2d(2, 2, ceil_mode=True, count_include_pad=False)` **trước** `Conv1×1(stride=1)` (`training/arch/resnet_parts.py:10-12`).

**Sơ đồ shortcut kiểu D khi `stride=2`:**
```text
Gốc:     x ── Conv1x1(stride=2) → BN              (bỏ 3/4 vị trí)
ResNet-D: x ── AvgPool2d(2x2, s2) → Conv1x1(s1) → BN   (lấy trung bình toàn bộ 4 vị trí)
```

**Ví dụ đời thường:** Shortcut cũ giống lấy một ô đại diện trong mỗi nhóm2×2; kiểu D giống lấy mức trung bình của nhóm. Mỗi vị trí có đóng góp vào trung bình, nhưng thông tin từng vị trí vẫn bị nén mất: nét mảnh cũng có thể mờ đi. Đây là feature map, không phải trực tiếp pixel RGB; không bảo đảm giữ nắp chai/ống hút tốt hơn trên dữ liệu dự án.

**Tham số (15 lớp):** tăng **+19,232** ở stem (`9,536 → 28,768`), tổng **`23,557,999`**. Tăng ít tham số không đồng nghĩa miễn phí về FLOPs, bộ nhớ kích hoạt hay thời gian; các chi phí đó chưa đo ở đây.

---

### 1.5. SE-ResNet-50 — Cơ chế chú ý theo kênh (*Squeeze-and-Excitation*)

**Điểm khác biệt so với ResNet-50:** Thêm khối `SE` (`Hu et al., 2018`, arXiv:1709.01507) vào **đầu ra `bn3(conv3)`** của mỗi `Bottleneck`, trước khi cộng shortcut (`training/arch/resnet_parts.py:37-48, 108, 114`).

**Sơ đồ khối `SE`:**
```text
u ∈ R^{C×H×W} ─┬─ GAP (Squeeze) ─→ z ∈ R^{C} ─→ Linear(C, C/16) ─→ ReLU ─→ Linear(C/16, C) ─→ Sigmoid ─→ s ∈ (0,1)^C
               │                                                                                                 │
               └────────────────────────────────────────── (×) theo từng kênh ───────────────────────────────────┘
```

**Công thức toán:**
- **Squeeze:** $z_c = \frac{1}{H \times W} \sum_{i=1}^{H} \sum_{j=1}^{W} u_c(i, j)$
- **Excitation:** $s = \sigma\bigl(W_2 \, \text{ReLU}(W_1 z)\bigr)$, với $W_1 \in \mathbb{R}^{(C/r)\times C}$, $W_2 \in \mathbb{R}^{C\times(C/r)}$, $r = 16$ (công thức lược bias; hai Linear trong code có bias). Code làm tròn `mid` lên bội số4, tối thiểu4; tại C=256/512/1024/2048 thì đúng C/16. **Chưa kiểm chứng** suy luận rằng công thức này tự tránh lỗi căn lề `DataParallel`; paper SE không đưa ra bảo đảm phần cứng đó.
- **Reweight (Scale):** $\tilde{u}_c = s_c \cdot u_c$

**Ví dụ đời thường:** Như bàn trộn âm thanh chỉ có nút giảm âm: kênh hữu ích có thể được giữ ở 0.9, kênh khác giảm còn0.1. Vì sigmoid cho hệ số0–1, SE không tự khuếch đại biên độ vượt đầu vào; nó thay đổi **tương quan giữa kênh**, tùy từng ảnh. Gán kênh cho “ánh kim loại/màu giấy” chỉ là minh họa, không phải diễn giải đã kiểm chứng của model. [SE, Mục 3.1–3.3, công thức 2–4](https://arxiv.org/pdf/1709.01507v1).

**Tham số (15 lớp):**
- `SE-ResNet-50`: **`26,069,759` (26.07M)** (+2.53M so với ResNet-50).
- `SE-ResNet-50-D`: **`26,088,991` (26.09M)**.

---

### 1.6. ResNeXt-50 (32×4d) — *Cardinality* và Grouped Convolution

**Điểm khác biệt so với ResNet-50:** Đề xuất trong *Aggregated Residual Transformations for Deep Neural Networks* (Xie et al., 2017, CVPR, arXiv:1611.05431). Thay vì 1 phép biến đổi `3×3` rộng, ResNeXt chia lớp giữa thành **`C = 32` nhánh song song (cardinality)**, mỗi nhánh xử lý `d = 4` kênh ở stage 1 (`width = 32 × 4 = 128`, sau đó nhân đôi qua mỗi stage: `128 → 256 → 512 → 1024`).

**Công thức toán:**
$$\mathcal{F}(x) = \sum_{i=1}^{C} \mathcal{T}_i(x), \quad C = 32$$
Trong code, **cả bottleneck** `dense1×1 → grouped3×3 → dense1×1` thực hiện cách viết gộp tương đương các nhánh đồng cấu trúc của paper ([ResNeXt, Mục 3.3, Hình 3](https://arxiv.org/pdf/1611.05431)). Chỉ conv3×3 tách nhóm; hai conv1×1 vẫn trộn thông tin giữa các nhóm. Đây không phải32 mô hình độc lập hoặc 32 vùng ảnh. Tốc độ GPU phải đo, không suy từ số nhóm.

**So sánh tham số bên trong 1 block `layer1[1]` (`256 → 256`):**
- `Bottleneck` thường (`width=64, groups=1`): `conv1=16,384`, `conv2=36,864`, `conv3=16,384` → **69,632** (conv only).
- `GroupedBottleneck` (`width=128, groups=32`): `conv1=32,768`, `conv2=4,608` (giảm **8 lần** ở `3×3`!), `conv3=32,768` → **70,144** (conv only).
*(Tổng toàn mạng ResNeXt-50 là **23.01M**, thậm chí **nhẹ hơn** ResNet-50 gốc **23.54M** khoảng 0.53M tham số.)*

**Ví dụ đời thường:** Thay vì thuê **1 chuyên gia** cố nhớ mọi loại chất liệu rác cùng lúc (từ vết nhăn túi nilon đến chữ trên lon nước), ta chia việc cho **32 chuyên gia nhỏ**, mỗi người chuyên soi một mẫu cục bộ đơn giản, rồi gộp ý kiến của cả 32 người lại.

---

### 1.7. SE-ResNeXt-50-D (32×4d) — Kiến trúc cuối cùng đã chốt

Kết hợp cả 3 cải tiến bổ trợ nhau trên cùng bộ khung ResNet-50 (`create_model("resnext50_32x4d_arch", num_classes=15, arch=("d", "se"))`):
- **ResNet-C/D trên nền B:** deep stem và shortcut lấy trung bình trước projection khi giảm kích thước; hiệu quả giữ thông tin phải kiểm tra thực nghiệm.
- **ResNeXt (`groups=32, width_per_group=4`):** đa dạng hóa biểu diễn không gian bằng 32 nhánh song song mà vẫn giữ gọn số tham số.
- **SE (`reduction=16`):** tính gate cho 256/512/1024/2048 kênh trên nhánh residual, trước khi cộng nhánh này với shortcut.
- **Zero-init BN cuối (`bn3.weight = 0`):** nhánh residual ban đầu bằng 0 (BN beta ban đầu 0); block trả `ReLU(shortcut(x))`. Chỉ là identity khi shortcut identity và x không âm; block đổi shape vẫn là projection/downsampling. Code cũng zero-init `bn2` của BasicBlock.

**Tổng tham số (15 lớp):** **`25,560,863` (25.56M)** — chỉ tăng ~8.6% so với ResNet-50 gốc (23.54M), và **nhẹ hơn** cả SE-ResNet-50-D (26.09M)!

---

## 2. Kiến trúc cuối cùng chi tiết từng lớp (`SE-ResNeXt-50-D`)

Đối chiếu trực tiếp với code: `training/arch/resnet_parts.py` và `training/arch/__init__.py`.

```text
Input (1, 3, 224, 224)
  │
  ▼
[STEM - ResNet-C] ──► (1, 64, 56, 56)           [28,768 params]
  Conv3x3(3→32, s=2) → BN → ReLU                [864 + 64]
  Conv3x3(32→32, s=1) → BN → ReLU               [9,216 + 64]
  Conv3x3(32→64, s=1) → BN → ReLU               [18,432 + 128]
  MaxPool2d(3x3, s=2, p=1)                      [0]
  │
  ▼
[GroupedBottleneck + SE + Shortcut-D] × (3, 4, 6, 3)
  x ──┬─ Conv1x1(in→w) → BN → ReLU
      │  → Conv3x3(w→w, groups=32, s=stride) → BN → ReLU
      │  → Conv1x1(w→out) → BN (zero-init γ ở bn3)
      │  → SE(out, mid=max(4, out//16))
      │  → (drop_path nếu bật cờ droppath; hiện tại = 0.0) ──┐
      │                                                       (+) → ReLU
      └─ shortcut phù hợp shape ─────────────────────────────┘
  │
  ▼
[HEAD]
  AdaptiveAvgPool2d(1×1) → (1, 2048, 1, 1) → flatten (1, 2048)
  Linear(2048 → 15) → (1, 15) logits            [30,735 params]
```

Shortcut có 3 trường hợp: cùng shape→Identity; chỉ đổi kênh (`layer1[0]`:64→256)→Conv1×1 s1+BN; giảm H/W (`layer2/3/4[0]`)→AvgPool2×2 s2→Conv1×1 s1+BN. Không đặt AvgPool vào mọi block.

### Bảng đầy đủ từng block (input `1×3×224×224`, 15 lớp)

| Stage / Block | `in → out` shape | `conv1` (1×1) | `conv2` (3×3, `g=32`) | `conv3` (1×1) | `SE` (`mid`) | `shortcut` | Tổng params block |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `stem` (3×`3×3` + Pool) | `3×224×224 → 64×56×56` | — | — | — | — | — | `28,768` |
| `layer1[0]` | `64×56×56 → 256×56×56` | `8,192` | `4,608` | `32,768` | `8,464` (`16`) | `16,896` (1×1 s1) | `71,952` |
| `layer1[1..2]` (×2) | `256×56×56 → 256×56×56` | `32,768` | `4,608` | `32,768` | `8,464` (`16`) | `0` (Id) | `79,632` mỗi block |
| `layer2[0]` | `256×56×56 → 512×28×28` | `65,536` | `18,432` | `131,072` | `33,312` (`32`) | `132,096` (Pool+1×1) | `382,496` |
| `layer2[1..3]` (×3) | `512×28×28 → 512×28×28` | `131,072` | `18,432` | `131,072` | `33,312` (`32`) | `0` (Id) | `315,936` mỗi block |
| `layer3[0]` | `512×28×28 → 1024×14×14` | `262,144` | `73,728` | `524,288` | `132,160` (`64`) | `526,336` (Pool+1×1) | `1,522,752` |
| `layer3[1..5]` (×5) | `1024×14×14 → 1024×14×14` | `524,288` | `73,728` | `524,288` | `132,160` (`64`) | `0` (Id) | `1,258,560` mỗi block |
| `layer4[0]` | `1024×14×14 → 2048×7×7` | `1,048,576` | `294,912` | `2,097,152` | `526,464` (`128`) | `2,101,248` (Pool+1×1) | `6,076,544` |
| `layer4[1..2]` (×2) | `2048×7×7 → 2048×7×7` | `2,097,152` | `294,912` | `2,097,152` | `526,464` (`128`) | `0` (Id) | `5,023,872` mỗi block |
| `pool` + `fc` | `2048×7×7 → 15` | — | — | — | — | — | `30,735` |
| **Tổng toàn mạng** | | | | | | | **`25,560,863`** |

*(Ghi chú: mỗi block còn cộng thêm tham số BatchNorm `bn1`, `bn2`, `bn3` nên `block_params` bằng tổng cột conv + SE + shortcut + BN.)*

### Đối chiếu từng thành phần với dòng code

| Thành phần | Vị trí trong repo |
| --- | --- |
| `shortcut` kiểu D (`AvgPool2d` + `Conv1×1 s=1` + `BN`) | `training/arch/resnet_parts.py:7-14` |
| Khối `SE` (`Linear(c, mid) → ReLU → Linear(mid, c) → sigmoid`) | `training/arch/resnet_parts.py:37-48` |
| `drop_path` (Stochastic Depth, chỉ bật khi có cờ `droppath`) | `training/arch/resnet_parts.py:51-56` |
| `BasicBlock` (ResNet-18/34) | `training/arch/resnet_parts.py:72-89` |
| `Bottleneck` (ResNet-50/101, hỗ trợ `d/eca/se/droppath`) | `training/arch/resnet_parts.py:92-115` |
| `GroupedBottleneck` (ResNeXt 32×4d + cờ `d/se/droppath`) | `training/arch/resnet_parts.py:118-129` |
| `ResNet` stem kiểu D (3 conv `3×3` + `MaxPool2d`) | `training/arch/resnet_parts.py:132-146` |
| Khởi tạo Kaiming + **zero-init `last_bn.weight`** | `training/arch/resnet_parts.py:169-173` |
| Head `pool → flatten → dropout(tuỳ chọn) → fc` | `training/arch/resnet_parts.py:160-182` |
| Đăng ký `resnext50_32x4d_arch` và cờ hợp lệ `se` | `training/arch/__init__.py:9-21` |
| Bản ResNeXt-50 gốc (không có cờ D/SE) | `training/arch/resnext.py:1-60` |
| Bản Res2Net-50 `26w 4s` để so sánh | `training/arch/res2net.py:1-82` |

---

## 3. Lý thuyết nền tảng

1. **Inductive Bias của CNN và vì sao hợp dữ liệu nhỏ train from scratch:**
   CNN có **tính cục bộ** và **chia sẻ trọng số theo vị trí**. Conv stride1 có tính đồng biến dịch chuyển trong điều kiện biên phù hợp: dịch input thì feature map dịch theo; không có nghĩa feature map giữ nguyên. Padding, stride/pooling có thể phá tính chất chính xác này; global pooling hỗ trợ giảm nhạy với vị trí. Đây là động cơ chọn CNN cho 10.335 ảnh train, **không phải chứng minh** mọi CNN hội tụ/khái quát tốt hơn ViT hay CvT trên tập nhỏ. CvT cũng có thành phần convolution; kết luận dự án cần thí nghiệm cùng điều kiện.
2. **Vì sao Grouped Convolution giảm tham số nhưng tăng biểu diễn:**
   Conv3×3 `W→W` dùng $9W^2$ trọng số; chia G nhóm dùng $9W^2/G$. Đây là so sánh **cùng W**, không phải toàn bottleneck hay toàn mạng. Khi tăng width64→128, conv3×3 giảm 8 lần so với bản 64 kênh dense, nhưng hai conv1×1 tốn hơn. Ví dụ `layer1[1]` ở trên thực tế70.144 so với 69.632 conv-weights; tổng toàn mạng vẫn ít hơn do cấu hình các block chuyển stage. Nhóm đặc trưng do học mà ra, không được gán sẵn chuyên môn hay lớp rác.
3. **Vì sao SE là *Channel Attention*:**
   Mỗi conv3×3 trộn lân cận trên feature map hiện tại; xếp nhiều conv thì vùng nhìn có thể phủ toàn ảnh. SE tạo **vector tóm tắt toàn bộ feature map** bằng GAP, rồi tính gate theo từng ảnh. Nó không giữ bố cục không gian trong vector này và không phải attention map chọn từng pixel.
4. **Các thành phần huấn luyện đi kèm:**
   - **BatchNorm (Ioffe & Szegedy, 2015):** chuẩn hóa theo thống kê mini-batch khi train; eval dùng running statistics. BN có thể hỗ trợ tối ưu với LR cao hơn, nhưng không suy ra riêng giá trị AdamW `1e-3` là tối ưu.
   - **ReLU:** tạo phi tuyến rẻ, giữ đạo hàm bằng `1` ở nhánh dương.
   - **Zero-init BN cuối:** nhánh residual bằng 0 lúc đầu; đầu ra là `ReLU(shortcut(x))`, không phải identity tại mọi block. Đây là khởi tạo, không khóa nhánh residual vĩnh viễn.
   - **Label smoothing & EMA:** là lựa chọn huấn luyện/đánh giá, không nằm trong `create_model`. Không suy ra hệ số0.1/0.998 từ hai file kiến trúc; phải đọc config của từng run nếu cần xác nhận chúng.

---

## 4. Kết quả thực nghiệm của dự án (15 nhãn `v2r3w`)

Recipe cơ bản được brief mô tả là **cosine tối đa 100 epoch, warmup 5, AdamW lr1e-3, wd0.1, patience 20, MIX=0, SAM=0, from scratch**. Đợt rà soát22/12/2026 đã đọc lại các CSV bên dưới (trừ ResNet-101-D), nhưng chưa đối chiếu đầy đủ config/split hash của từng run; không coi bảng là chứng minh nhân quả riêng từng cải tiến. **Không có ngưỡng nhiễu cố định0.6 hay 1 điểm F1** dùng chung mọi kiến trúc/dataset. `±` dưới đây là độ lệch chuẩn mẫu qua3 seed, không phải khoảng tin cậy hay kiểm định ý nghĩa.

| Model / Biến thể | Số seed | Val macro-F1 | Test macro-F1 | Test accuracy | Best epoch | Nguồn file |
| --- | :---: | ---: | ---: | ---: | :---: | --- |
| Baseline `ResNet-50` (seed 42) | 1 (seed 42) | `81.76` | `82.29` | `83.40` | 78 | `results/arch-15c-v2r3w/resnet50/seed42/results.csv` |
| Baseline `ResNet-50` — **3 seed** (nhánh `feat/waste15-v2r3w-baselines`) | 3 (42/123/777) | `82.01 ± 0.43` | `81.24 ± 0.46` | `82.27 ± 0.43` | 77/91/72 | `results/baseline-3models-15c-wd01/r50/` (trên nhánh đó) |
| `ResNet-50` (seed 777) | 1 (seed 777) | `81.87` | `81.00` | `81.80` | 81 | `results/arch-15c-v2r3w/resnet50/seed777/results.csv` |
| `ResNet-50-D` (`d`) | 1 (seed 42) | `81.71` | `80.51` | `81.88` | 56 | `results/arch-15c-v2r3w/resnet50-d/seed42/results.csv` |
| `SE-ResNet-50` (`se`) | 1 (seed 42) | `81.18` | `80.90` | `81.54` | 73 | `results/arch-15c-v2r3w/se-resnet50/seed42/results.csv` |
| `SE-ResNet-50-D` (`d,se`) — **3 seed** | **3 (42/123/777)** | `84.57 ± 0.94` | **`83.33 ± 0.71`** | `84.31 ± 0.58` | 100/94/98 | `results/arch-15c-v2r3w/se-resnet50-d/seed{42,123,777}/results.csv` |
| `SE-ResNet-50-D` + DropPath/Dropout | 1 (seed 42) | `84.89` | `83.04` | `83.83` | 69 | `results/arch-15c-v2r3w/se-resnet50-d-droppath-dropout/seed42/results.csv` |
| `ResNeXt-50 (32×4d)` | 1 (seed 42) | `82.49` | `83.32` | `84.34` | 76 | `results/arch-15c-v2r3w/resnext50/seed42/results.csv` |
| `Res2Net-50 (26w 4s)` | 1 (seed 42) | `82.06` | `81.52` | `82.47` | 78 | `results/arch-15c-v2r3w/res2net50/seed42/results.csv` |
| **`SE-ResNeXt-50-D (32×4d)`** — **3 seed** | **3 (42/123/777)** | **`85.45 ± 0.31`** | **`84.86 ± 0.18`** | **`85.61 ± 0.22`** | 58/—/83 | `results/arch-15c-v2r3w/se-resnext50-d/` (seed 123: số từ log, xem `seed123/NOTE.md`) |
| `SE-ResNet-101-D` | 1 (seed 42) | `85.10` | `83.69` | `84.08` | — | Số từ log huấn luyện (xem `results/arch-15c-v2r3w/se-resnet101-d/seed42/NOTE.md`); không có `results.csv` |

*SE-ResNet-50-D: s42 `83.96`, s123 `83.46`, s777 `82.57` → `83.33 ± 0.71`. SE-ResNeXt-50-D: s42 `84.69`, s123 `84.84` (từ log), s777 `85.05` → `84.86 ± 0.18` (độ lệch chuẩn mẫu). So với baseline ResNet-50 3 seed (`81.24`), SE-ResNeXt-50-D hơn khoảng 3,6 điểm macro-F1 và kiểm định McNemar chính xác ghép cặp trên cùng tập test cho p nhỏ ở các seed có file dự đoán (xem `docs/results-waste15-se-resnext-d.md`, mục 4.3). Hai baseline ResNet-50 chạy trên phần cứng/notebook khác nhau lệch tới 1,5 điểm cùng seed 42; D đơn lẻ (80,51) và SE đơn lẻ (80,90) không hơn baseline, nên chưa thể gán mức tăng cho riêng thành phần nào. Chọn checkpoint/cấu hình bằng validation; test dùng báo cáo cuối.*

---

## 5. Danh sách nguồn & trích dẫn paper

1. **He, K., Zhang, X., Ren, S., & Sun, J. (2016).** [Deep Residual Learning for Image Recognition](https://arxiv.org/pdf/1512.03385). CVPR2016; Mục3.1–3.3, Hình2/5, Bảng1: residual, BasicBlock/Bottleneck, quy ước depth. Đã đọc full text.
2. **He, K., Zhang, X., Ren, S., & Sun, J. (2016).** [Identity Mappings in Deep Residual Networks](https://arxiv.org/pdf/1603.05027). ECCV2016; Mục2, công thức4–5 và Mục4: điều kiện identity/pre-activation. Đã đọc full text.
3. **Xie, S., Girshick, R., Dollár, P., Tu, Z., & He, K. (2017).** [Aggregated Residual Transformations for Deep Neural Networks](https://arxiv.org/pdf/1611.05431). CVPR2017; Mục3.3, công thức3, Hình3: các cách viết bottleneck tương đương. Đã đọc full text.
4. **Hu, J., Shen, L., & Sun, G. (2018).** [Squeeze-and-Excitation Networks — bản đầu](https://arxiv.org/pdf/1709.01507v1). CVPR2018 (preprint2017); Mục3.1–3.3, công thức2–4, Hình1/3: SE và vị trí trước cộng shortcut. [Bản mở rộng v4,2019](https://arxiv.org/pdf/1709.01507) có thêm Samuel Albanie và Enhua Wu; không trộn danh sách tác giả bản mở rộng với bản conference. Đã đọc các mục liên quan của hai bản.
5. **He, T., Zhang, Z., Zhang, H., Zhang, Z., Xie, J., & Li, M. (2019).** [Bag of Tricks for Image Classification with Convolutional Neural Networks](https://arxiv.org/pdf/1812.01187). CVPR2019; Mục3.1 zero-gamma; Mục4.2/Hình2 B/C/D; Mục5 cosine/label smoothing. Đã đọc full text các mục dùng đối chiếu.
6. **Ioffe, S., & Szegedy, C. (2015).** *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift.* arXiv:`1502.03167`. (Dùng cho: vai trò chuẩn hóa mini-batch của BatchNorm.)
7. **Huang, G., Sun, Y., Liu, Z., Sedra, D., & Weinberger, K. Q. (2016).** *Deep Networks with Stochastic Depth.* arXiv:`1603.09382`. (Dùng cho: `drop_path` khi bật cờ `droppath`.)
8. **Gao, S.-H., Cheng, M.-M., Zhao, K., Zhang, X.-Y., Yang, M.-H., & Torr, P. (2019).** *Res2Net: A New Multi-scale Backbone Architecture.* IEEE TPAMI 2021. arXiv:`1904.01169`. (Dùng cho: đối chứng `Res2Net-50 26w 4s` trong `training/arch/res2net.py`.)
9. **Wang, Q., Wu, B., Zhu, P., Li, P., Zuo, W., & Hu, Q. (2020).** *ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks.* arXiv:`1910.03151`. (Dùng cho: đối chứng `ECA` trong `training/arch/resnet_parts.py`.)

---

## 6. Giới hạn / chưa kiểm chứng

- **Phạm vi nguồn22/12/2026:** đã mở PDF ResNet, Identity Mappings, ResNeXt, SE và Bag of Tricks qua arXiv, đọc các mục liên quan (CVF PDF qua công cụ web trả lỗi nên chuyển sang bản arXiv công khai). Các tài liệu phụ6–9 chỉ xác nhận metadata/abstract trong đợt này; chưa đọc lại full PDF của chúng, không dùng để khẳng định chi tiết triển khai repo giống hệt paper.
- **`SE-ResNeXt-50-D` seed 123:** bộ điều khiển Colab chết khi tải kết quả cuối nên không có `results.csv` hay file dự đoán; số liệu lấy từ dòng benchmark của log huấn luyện, chưa tính lại từ checkpoint (xem `results/arch-15c-v2r3w/se-resnext50-d/seed123/NOTE.md`).
- **`SE-ResNet-101-D` (`83.69` test F1, 1 seed):** số lấy từ log huấn luyện vì job bị khởi động lại trước khi tải được `results.csv`; không phải kết quả đã kiểm chứng bằng file.
- **Chi phí FLOPs thực tế** chưa được đo bằng profiler (tài liệu chỉ báo cáo số tham số và kích thước tensor chính xác từ PyTorch CPU).

### Ghi chú rà soát22/12/2026

Đã đo lại 8 cấu hình bằng `create_model`, `num_classes=15`, CPU; một forward eval/inference ở bản cuối với input1×3×224×224 xác nhận mọi shape stage và tổng 25.560.863 tham số. Bảng tham số giữ nguyên. Đã sửa: điều kiện công thức gradient; baseline đã có B; RF của deep stem; giới hạn AvgPool/zero-init; gate SE và tuyên bố căn lề chưa kiểm chứng; trộn kênh trong ResNeXt; equivariance khác invariance; suy luận về seed; tác giả/phiên bản và liên kết paper. Không sửa code huấn luyện, không truy cập `training/colab/`, không chạy GPU/Colab/Kaggle.
