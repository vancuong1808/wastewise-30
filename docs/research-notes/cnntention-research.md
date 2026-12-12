# CNNtention và attention trong mạng tích chập

*24/11/2026 · Phân loại ảnh · Ưu tiên CIFAR và thí nghiệm trên CPU*

## Kết luận cho dự án

**Benchmark của dự án là TrashNet**, bộ ảnh phân loại rác sinh hoạt thành sáu nhóm. EuroSAT RGB và GTSRB là các lựa chọn đã khảo sát. Các bảng CIFAR‑10 bên dưới cung cấp ngữ cảnh cho preprint gốc. [TrashNet, nguồn tác giả](https://github.com/garythung/trashnet)

## TrashNet cho thí nghiệm CNN + attention

TrashNet có 2.527 ảnh chụp vật thể trên nền trắng, gồm giấy (594), thủy tinh (501), nhựa (482), kim loại (410), bìa carton (403) và rác khác (137). Mỗi thư mục ảnh ứng với một nhãn. Đối với vòng CPU đầu tiên, dùng ảnh RGB, thu về 96×96 sau khi đệm giữ tỉ lệ ảnh và đưa qua CNN ba khối. So sánh baseline với cùng CNN gắn CBAM sau khối cuối. Dò ảnh trùng trước khi chia, giữ ảnh trùng trong một tập hoặc loại nhóm có nhãn mâu thuẫn, rồi lưu split phân tầng 70/15/15. Tăng cường và cân bằng mẫu chỉ trên train. Báo cáo accuracy, F1 trung bình theo lớp và ma trận nhầm lẫn vì lớp rác khác nhỏ hơn. [Ảnh và phân bố lớp của tác giả](https://github.com/garythung/trashnet)

Bản cục bộ ở `data/trashnet/dataset-resized/` đã đọc được cả 2.527 ảnh bằng Torchvision và Pillow. So khớp mã băm pixel RGB phát hiện ba nhóm ảnh trùng mang nhãn khác nhau. Nên loại các nhóm này khỏi lần chia tập đầu tiên.

Paper dùng TrashNet báo cáo ResNet‑50 **74,42%**, thêm SE **93,47%**, thêm CBAM **95,74%**. Tác giả mô tả cân bằng mẫu tổng hợp trước khi chia tập 70/20/10, nên các điểm này có nguy cơ bị ảnh tương tự đi qua ranh giới train/test. Nền trắng của bộ ảnh cũng giới hạn kết luận về ảnh chụp rác trong nhà hoặc ngoài đường. Hai biến thể CNN của repo cần được so sánh trên cùng split và cũng nên xem nhầm lẫn giấy với carton. [Paper, §IV và §V](https://ojs.istp-press.com/jait/article/download/709/609?inline=1) · [Điều kiện chụp của TrashNet](https://github.com/garythung/trashnet)

**CNNtention** là tên một preprint của nhóm sinh viên Georgia Tech so sánh ResNet‑20 với ba biến thể attention. Trên CIFAR‑10, baseline đạt **90,96%** top‑1. Self-attention một đầu đạt **91,44%** (+0,48 điểm phần trăm), CBAM đạt **91,32%** (+0,36), và self-attention nhiều đầu đạt **91,06%** (+0,10). CBAM có thời gian huấn luyện ngắn nhất trong Bảng 3. Độ tin cậy cao đối với cách đọc bảng, trung bình đối với kết luận rằng riêng attention gây ra mức tăng vì cấu hình huấn luyện thay đổi và bảng thiếu độ phân tán qua nhiều lần chạy. [CNNtention, §§5.1–5.2](https://arxiv.org/html/2412.11657v1#S5)

**CBAM** là một trong ba biến thể của preprint gốc. **SimAM** là đối chứng bổ sung đơn giản nhất trong các paper chọn lọc, với kết quả của năm lần chạy trên cùng backbone ResNet‑20. Weighted SelfAtt là bước kế tiếp nếu muốn kiểm tra khả năng kết hợp thông tin ở các vị trí xa nhau. [CNNtention](https://arxiv.org/html/2412.11657v1) · [SimAM, §4.1 và Bảng 2](https://proceedings.mlr.press/v139/yang21o/yang21o.pdf)

## Dataset thay thế và paper đối chiếu

| Dataset | Tải và tiền xử lý | Kết quả báo cáo |
|---|---|---|
| [EuroSAT RGB](https://zenodo.org/records/7711810) | Bản JPEG 94,7 MB, 27.000 ảnh vệ tinh RGB 64×64, 10 lớp. Dùng `ImageFolder` và lưu chỉ số chia tập. Preprint dùng 70/15/15 (18.900/4.050/4.050), seed 42, chuẩn hóa theo ImageNet và dùng xoay/lật cùng các phép tăng cường khác chỉ cho tập train. | CNN cơ bản 94,30%, CNN gắn CBAM 95,98%. Độ sâu, số tham số và lịch học cũng thay đổi, nên mức tăng 1,68 điểm là kết quả của cả cấu hình. Với repo, dùng cùng một CNN nhỏ và chỉ bật/tắt CBAM. [Preprint EuroSAT, §3](https://arxiv.org/html/2510.15527v1#S3) |
| [GTSRB](https://github.com/houbensebastian/GermanTrafficSignBenchmarks#gtsrb--german-traffic-sign-recognition-benchmark) | Hơn 50.000 ảnh biển báo, 43 lớp, kích thước gốc thay đổi. `torchvision.datasets.GTSRB` có train/test. Khi tách validation, giữ những ảnh thuộc cùng một lượt ghi hình của biển báo trong cùng tập. Paper dùng đầu vào 128×128 và báo cáo crop giữa 90. [Torchvision](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.GTSRB.html) | MobileNetV2 **98,13 ± 0,57%**, thêm CBAM **98,01 ± 1,07%** trên test sạch, năm seed. Thử nghiệm bỏ tăng cường dữ liệu cho kết quả **95,61 → 97,12%**. Hiệu quả của CBAM phụ thuộc điều kiện huấn luyện. [Paper, Bảng 4/5/9](https://www.mdpi.com/1999-4893/19/7/557) · [Mã tác giả](https://github.com/KlausCaka1/MDPI-Traffic-Sign) |
| [SVHN](https://ufldl.stanford.edu/housenumbers/) | Ảnh RGB chữ số 32×32, 73.257 train và 26.032 test. Dùng hai file `.mat` train/test, có thể để tập extra ngoài vòng đầu. Bộ nạp Torchvision cần SciPy và tự đổi nhãn chữ số 0 từ 10 về 0. Giữ hướng chữ số khi tăng cường dữ liệu. [Torchvision](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.SVHN.html) | ResNet‑50 đạt **93,86%**, thêm SE **94,18%**, thêm CBAM **94,80%**. Kết quả là mốc theo backbone của paper. [Paper SDERM, Bảng 2](https://onlinelibrary.wiley.com/doi/full/10.1002/ima.70131) |
| [Fashion‑MNIST](https://github.com/zalandoresearch/fashion-mnist) | 60.000 train, 10.000 test, ảnh xám 28×28, 10 lớp quần áo và phụ kiện. Dùng `torchvision.datasets.FashionMNIST` hoặc tải tệp gốc của Zalando. Mô hình nhỏ có thể nhận trực tiếp ảnh một kênh. [Torchvision](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.FashionMNIST.html) | ResNet‑50 **92,55 → 92,58%** khi thêm CBAM, tăng 0,03 điểm. Phù hợp để kiểm tra pipeline và kiểm tra giả thuyết attention chỉ giúp trong một số điều kiện. [Paper SDERM, Bảng 2](https://onlinelibrary.wiley.com/doi/full/10.1002/ima.70131) |

Vòng đầu trên EuroSAT có thể giữ ảnh 64×64, dùng CNN ba khối, gắn CBAM sau nhóm cuối và chạy hai biến thể với cùng tập train/validation/test, phép tăng cường, lịch học và seed. Báo cáo top‑1, F1 trung bình theo lớp và thời gian trên CPU. Nếu mục tiêu là lặp lại một thiết kế đã công bố có đối chứng chặt hơn, dùng GTSRB và theo notebook MobileNetV2 có/không CBAM. [Preprint EuroSAT, §3](https://arxiv.org/html/2510.15527v1#S3) · [Paper GTSRB, §§3–4](https://www.mdpi.com/1999-4893/19/7/557)

## 1. CNN và attention đóng vai trò gì?

**Mạng nơ-ron tích chập (Convolutional Neural Network, CNN)** quét những vùng nhỏ của ảnh bằng cùng một bộ lọc. Các tầng đầu học phản ứng với chi tiết như cạnh và họa tiết. Các tầng sau kết hợp các phản ứng ấy thành đặc trưng có ngữ cảnh rộng hơn. **ResNet** thêm đường tắt để một khối học phần điều chỉnh `F(x)` và trả về `x + F(x)`. ResNet‑20 cho CIFAR có ba nhóm khối với 16, 32 và 64 kênh đặc trưng. Có thể hình dung mỗi kênh là một bản đồ phản ứng của bộ dò đặc trưng. [ResNet, §4.2](https://arxiv.org/pdf/1512.03385) · [CNNtention, §4](https://arxiv.org/html/2412.11657v1#S4)

| Cơ chế | Khối làm gì với bản đồ đặc trưng? |
|---|---|
| SE và ECA | Tóm tắt bản đồ rồi cho mỗi **kênh** một trọng số. SE dùng hai lớp kết nối đầy đủ. ECA dùng tích chập một chiều trên mô tả kênh. |
| CBAM | Tính trọng số theo **kênh** bằng pooling trung bình và cực đại, sau đó tính mặt nạ theo **vị trí** bằng tích chập 7×7. |
| SimAM | Tính trọng số cho từng giá trị ở mỗi kênh và vị trí dựa trên độ khác biệt của giá trị đó với các vị trí cùng kênh. Khối có một siêu tham số cố định và không thêm tham số học được. |
| SelfAtt và MHA | Tạo query, key và value từ cùng bản đồ. Mỗi vị trí lấy tổng có trọng số của thông tin từ các vị trí khác. MHA chạy phép tính qua nhiều đầu với các phép chiếu khác nhau. |

[SE](https://arxiv.org/html/1709.01507) · [ECA-Net](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wang_ECA-Net_Efficient_Channel_Attention_for_Deep_Convolutional_Neural_Networks_CVPR_2020_paper.pdf) · [CBAM](https://arxiv.org/abs/1807.06521) · [SimAM](https://proceedings.mlr.press/v139/yang21o/yang21o.html) · [CNNtention, §4.3](https://arxiv.org/html/2412.11657v1#S4.SS3)

Với self-attention tính trực tiếp trên ảnh đặc trưng 32×32, mỗi đầu có 1.024 vị trí và khoảng một triệu điểm số cặp cho mỗi ảnh. Ở bản đồ 8×8, con số còn 4.096. Đó là lý do để thử attention ở nhóm cuối khi thăm dò chi phí trên CPU. Biến thể này là một thí nghiệm riêng, vì CNNtention đặt SelfAtt và MHA ở nhiều nhóm. [CNNtention, §4.3](https://arxiv.org/html/2412.11657v1#S4.SS3) · [Bello và cộng sự, §3.2](https://arxiv.org/pdf/1904.09925)

## 2. Dataset và cách xử lý

| Dataset | Quy mô và split gốc | Cách dùng trong các paper |
|---|---|---|
| [CIFAR‑10, nguồn tác giả và bản tải](https://cave.cs.toronto.edu/kriz/cifar.html) | 60.000 ảnh màu 32×32, 10 lớp. 50.000 train, 10.000 test. Bản Python khoảng 163 MB. | Benchmark chính của CNNtention. Paper mô tả 45.000 train + 5.000 validation khi dò cấu hình. Train lật ngang ngẫu nhiên, đệm 4 pixel và crop về 32×32. Chuẩn hóa train/test, test giữ ảnh gốc. ResNet gốc trừ trung bình theo pixel, còn mã CNNtention dùng chuẩn hóa mean/std theo kênh. |
| [CIFAR‑100, nguồn tác giả và bản tải](https://cave.cs.toronto.edu/kriz/cifar.html#cifar100) | 60.000 ảnh màu 32×32, 100 lớp chi tiết, 20 nhóm lớn. 50.000 train, 10.000 test. Bản Python khoảng 161 MB. | SE, SimAM, Probabilistic Attention Map và Bello dùng bài toán 100 lớp. SE và SimAM mô tả pad/crop/flip lúc train. SimAM dùng phần tách từ train để chọn hệ số `λ`. Bello báo cáo chuẩn hóa trung bình, flip và crop. |
| [MNIST, bộ nạp Torchvision](https://docs.pytorch.org/vision/stable/generated/torchvision.datasets.MNIST.html) | 70.000 ảnh xám 28×28 của chữ số 0–9. 60.000 train, 10.000 test. | CNNtention đổi đầu vào từ 3 kênh sang 1 và chuyển siêu tham số từ CIFAR‑10, chủ yếu để minh họa Grad-CAM, tức bản đồ nhiệt khu vực ảnh ảnh hưởng đến dự đoán. Mã Torchvision có mirror tải và checksum. |
| [ImageNet‑1K, tải chính thức](https://www.image-net.org/challenges/LSVRC/2012/2012-downloads.php) | 1.000 lớp, khoảng 1,28 triệu train và 50.000 validation. Trang tải ảnh gốc yêu cầu đăng nhập và liệt kê khoảng 138 GB train. | Benchmark đối chiếu của SE, CBAM, ECA, SimAM và Bello. CBAM dùng crop 224×224 khi đánh giá. ECA mô tả crop train 224×224 và lật ngang, khi đánh giá resize cạnh ngắn về 256 rồi center crop 224. |

[CNNtention, §§3–5](https://arxiv.org/html/2412.11657v1#S3) · [Mã cấu hình CNNtention](https://github.com/AttentionSeekers/CNNtention/blob/main/experiment_configs.py) · [ResNet, §4.2](https://arxiv.org/pdf/1512.03385) · [SE, §V-A](https://arxiv.org/html/1709.01507) · [SimAM, §§4.1–4.2](https://proceedings.mlr.press/v139/yang21o/yang21o.pdf) · [Bello, Phụ lục A](https://arxiv.org/pdf/1904.09925) · [CBAM, §4.1](https://www.ecva.net/papers/eccv_2018/papers_ECCV/papers/Sanghyun_Woo_Convolutional_Block_Attention_ECCV_2018_paper.pdf) · [ECA-Net, §4.1](https://openaccess.thecvf.com/content_CVPR_2020/papers/Wang_ECA-Net_Efficient_Channel_Attention_for_Deep_Convolutional_Neural_Networks_CVPR_2020_paper.pdf)

Cách chia tập trong preprint lấy validation từ 50.000 ảnh train. Dùng transform riêng cho train và validation để random crop/flip chỉ chạy trên train. Chọn checkpoint theo validation và đánh giá test sau khi chốt cấu hình. [Định dạng CIFAR](https://cave.cs.toronto.edu/kriz/cifar.html)

## 3. Đọc sát kết quả CNNtention

| ResNet‑20 | CIFAR‑10 top‑1 | Chênh với baseline | Thời gian train CIFAR‑10 | MNIST accuracy |
|---|---:|---:|---:|---:|
| Baseline | 90,96% | — | 3,7 giờ | 98,52% |
| SelfAtt | **91,44%** | **+0,48 điểm** | 2,9 giờ | **99,30%** |
| MHA | 91,06% | +0,10 điểm | 5,1 giờ | 98,84% |
| CBAM‑16 | 91,32% | +0,36 điểm | **1,8 giờ** | 98,00% |

Nguồn số liệu là Bảng 3. Với 10.000 ảnh test CIFAR‑10, +0,48 và +0,36 điểm tương ứng chênh lệch ròng khoảng 48 và 36 dự đoán đúng. CBAM chỉ kém SelfAtt 0,12 điểm trên CIFAR‑10 và thấp hơn baseline 0,52 điểm trên MNIST. So sánh thời gian cần tính đến optimizer, lịch học, dừng sớm và phần cứng. Paper nêu MHA khoảng 5 giờ trên NVIDIA A100 và 7,5–8 giờ trên T4. Bảng thiếu thời gian suy luận và độ lệch qua các lần huấn luyện. [CNNtention, §§5.1–5.2](https://arxiv.org/html/2412.11657v1#S5)

- **Tách tham chiếu khỏi baseline ghép cặp.** ResNet‑20 của He và cộng sự có error 8,75%, tương đương accuracy 91,25%, trên CIFAR‑10. CNNtention dùng baseline 90,96% trong Bảng 3. Vì vậy +0,48 điểm của SelfAtt tính theo baseline nội bộ. Mức chênh so với ResNet gốc là +0,19 điểm, với điều kiện huấn luyện giữa hai công trình có khác biệt. [ResNet, Bảng 6](https://arxiv.org/pdf/1512.03385) · [CNNtention, Bảng 3](https://arxiv.org/html/2412.11657v1#S5)
- **Phép thử weighted SelfAtt.** Nhóm thêm đường tắt `x + w·attention(x)`, với `w` bắt đầu từ 0, để mạng ban đầu truyền tiếp đặc trưng của CNN. Trong phép thử này, accuracy trên validation là 90,01% so với 88,00% ở biến thể không học trọng số. Đây là kết quả của phép thử cấu hình, trên tập khác với các số test ở Bảng 3. [CNNtention, §5.1](https://arxiv.org/html/2412.11657v1#S5.SS1)
- **Paper và mã có nhiều cấu hình.** Paper mô tả split tuning 45k/5k và MHA tám đầu. Mã công khai có cấu hình `self_att_tuning` với validation 20% và mục `num_heads=4` trong cấu hình MHA. Giá trị trong cấu hình cần đối chiếu với tham số model thực nhận trước khi gán cho lần chạy. Paper mô tả CBAM sau residual block, còn repo có hai cách chèn và cấu hình hiện nhập lớp có ba CBAM sau ba nhóm. Chưa xác minh được phiên bản code, vị trí CBAM và thiết lập tương ứng từng hàng Bảng 3 từ log MLflow. [CNNtention, §§3–5](https://arxiv.org/html/2412.11657v1#S3) · [Cấu hình](https://github.com/AttentionSeekers/CNNtention/blob/main/experiment_configs.py) · [CBAM sau nhóm](https://github.com/AttentionSeekers/CNNtention/blob/main/models/resnet_cbam.py) · [CBAM theo khối](https://github.com/AttentionSeekers/CNNtention/blob/main/models/resnet_cbam_bw_layers.py)
- **Tách transform và tiêu chí dừng.** Pipeline công khai gắn transform train vào dataset trước khi truyền nó cho cơ chế chia validation. Nó cũng có nhánh theo dõi lỗi test và có thể dừng theo lỗi này nếu đồng thời bật hai cờ liên quan. Thí nghiệm mới nên dùng validation với transform xác định và dừng theo validation. [Pipeline của tác giả](https://github.com/AttentionSeekers/CNNtention/blob/main/pipeline_template.py)

## 4. Paper chọn lọc theo độ khó

Mỗi mức cải thiện bên dưới được tính trong chính paper và trên cùng dataset. Các số CIFAR‑10 của CNNtention, SimAM và Probabilistic Attention Map đến từ những quy trình huấn luyện riêng. So sánh trực tiếp các module này cho repo cần chạy lại với cùng backbone, split và ngân sách huấn luyện.

| Mức | Paper và ý tưởng | Số liệu ghép cặp và cách đọc |
|---|---|---|
| Cơ bản | [Deep Residual Learning, CVPR 2016](https://arxiv.org/pdf/1512.03385). Đọc §4.2 và Bảng 6 để dựng baseline CIFAR. | CIFAR‑10, ResNet‑20 → ResNet‑32 đạt **91,25% → 92,49%** top‑1, quy đổi từ test error. Số tham số tăng từ 0,27 lên 0,46 triệu. Đây là tham chiếu cho lựa chọn tăng chiều sâu. |
| Cơ bản | [Squeeze-and-Excitation, bản mở rộng](https://arxiv.org/html/1709.01507). Khối tái cân bằng theo kênh. Đọc §§III, V-A. | ResNet‑110 có test error CIFAR‑10 **6,37% → 5,21%** và CIFAR‑100 **26,88% → 23,85%** khi thêm SE. Bộ số mốc trên thuộc bản mở rộng, Bảng IV/V. |
| Cơ bản, ưu tiên | [SimAM, ICML 2021](https://proceedings.mlr.press/v139/yang21o/yang21o.pdf). Module không thêm tham số học được. Đọc §4.1, Bảng 2 và [mã tác giả](https://github.com/ZjjConan/SimAM). | ResNet‑20, 5 lần chạy. CIFAR‑10 **92,33 ± 0,19 → 92,73 ± 0,18%** (+0,40). CIFAR‑100 **68,88 ± 0,15 → 69,57 ± 0,40%** (+0,69). Cùng bảng, +SE đạt 92,42/69,45%, +CBAM 92,60/69,47%, +ECA 92,35/68,89%. Các biến thể có cùng backbone. |
| Tầm trung, ưu tiên | [CBAM, ECCV 2018](https://www.ecva.net/papers/eccv_2018/papers_ECCV/papers/Sanghyun_Woo_Convolutional_Block_Attention_ECCV_2018_paper.pdf). Kênh rồi vị trí. Đọc §§3–4.2. | ImageNet‑1K validation, ResNet‑18: top‑1 error **29,60% → 29,27%**, +SE là 29,41% (Bảng 4). CIFAR‑10 có kết quả riêng trong preprint CNNtention và paper SimAM. |
| Tầm trung | [Probabilistic Attention Map, Sensors 2024](https://www.mdpi.com/1424-8220/24/24/8187). Tính trọng số từ phân bố Laplace của activation. Đọc §§3.4, 4 và [mã tác giả](https://github.com/ownEyes/Sensors-PAM-Laplace). | ResNet‑20, 5 lần chạy. CIFAR‑10 **91,19 ± 0,18 → 91,62 ± 0,16%**, CIFAR‑100 **66,07 ± 0,41 → 66,86 ± 0,12%**. FLOPs công bố trên CIFAR‑10 đều 41,31 triệu sau làm tròn. Trên CIFAR‑10 với MobileNetV2, top‑1 lại giảm từ 93,82% xuống 93,71%. |
| Nâng cao | [Attention Augmented Convolutional Networks, ICCV 2019](https://arxiv.org/pdf/1904.09925). Ghép đầu ra convolution với self-attention có vị trí tương đối 2D. | CIFAR‑100, Wide ResNet‑28‑10 **80,3 → 81,6%** top‑1, +SE đạt 81,0%. Theo Bảng 1, FLOPs 10,4 → 10,9 tỷ. Phụ lục ghi 500 epoch trên 8 GPU V100, batch size và weight decay khác giữa nhóm. Đọc để hiểu kiến trúc và vị trí đặt attention, vượt ngân sách phù hợp cho vòng đầu trên CPU. |

Trong bảng SimAM, dấu ± là độ lệch chuẩn của năm lần huấn luyện. Chênh lệch SimAM và CBAM chỉ 0,13 điểm trên CIFAR‑10 và 0,10 điểm trên CIFAR‑100. Hai mức chênh nhỏ cần kiểm tra lại qua các lần chạy ghép cặp trước khi chọn biến thể dựa trên accuracy. Trong bài Probabilistic Attention Map, bảng thực nghiệm cho thấy kết quả phụ thuộc backbone. [SimAM, Bảng 2](https://proceedings.mlr.press/v139/yang21o/yang21o.pdf) · [Probabilistic Attention Map, Bảng 3–5](https://www.mdpi.com/1424-8220/24/24/8187#sec4-sensors-24-08187)

## 5. Giao thức tham khảo từ nghiên cứu CIFAR

1. **Lần chạy kiểm tra.** Dùng CIFAR‑10 và một ResNet‑20 cho ảnh 32×32. Chạy ít epoch với baseline và CBAM để xác nhận dữ liệu, loss, lưu checkpoint, đánh giá và thời gian mỗi epoch. Kết quả sớm dùng để dự trù thời gian huấn luyện. [ResNet, §4.2](https://arxiv.org/pdf/1512.03385) · [CNNtention, §4.1](https://arxiv.org/html/2412.11657v1#S4.SS1)
2. **So sánh có kiểm soát.** Chạy `ResNet‑20`, `+CBAM` và `+SimAM` với cùng split, augmentation, optimizer, batch size, lịch learning rate và số bước cập nhật. Ghi vị trí và số khối attention. Dùng ít nhất ba seed ghép cặp, ưu tiên năm nếu thời gian cho phép. Báo cáo mean ± độ lệch chuẩn của test top‑1, chênh ghép cặp theo seed, số tham số, giây mỗi epoch và độ trễ suy luận đo trên cùng CPU. Nếu dò cấu hình riêng, dùng cùng ngân sách validation và ghi riêng kết quả đợt đó. [SimAM, §4.1 và Bảng 2](https://proceedings.mlr.press/v139/yang21o/yang21o.pdf) · [So sánh FLOPs và thời gian thực thi, §4.3](https://link.springer.com/article/10.1007/s11063-023-11161-z)
3. **Mở rộng theo câu hỏi.** Nếu muốn kiểm tra cách mô hình kết hợp các vùng ảnh, thêm weighted SelfAtt sau nhóm cuối và ghi rõ vị trí. Nếu muốn kiểm tra lợi ích khi phân loại chi tiết hơn, chạy lại cặp tốt nhất trên CIFAR‑100 với cùng giao thức và đầu ra 100 lớp. Đưa MHA vào sau khi đã đo chi phí SelfAtt. [CNNtention, §§4.3–5.1](https://arxiv.org/html/2412.11657v1#S4.SS3) · [CIFAR‑100](https://cave.cs.toronto.edu/kriz/cifar.html#cifar100)

Mốc tham khảo khi muốn tái lập: baseline CNNtention ghi SGD, tức hạ gradient ngẫu nhiên, momentum 0,9, batch 128, learning rate 0,1 và weight decay 0,0001. Paper nêu 182 epoch và giảm learning rate tại epoch 91/136. Với SimAM, cấu hình công bố dùng batch 128, SGD momentum 0,9, weight decay 0,0005, `λ=0,0001`, giảm learning rate ở bước 32k/48k, kết thúc ở 64k bước. Khi đổi kích thước tập train hay batch size, số bước mỗi epoch thay đổi. Cần ghi rõ đơn vị khi chuyển mốc huấn luyện. [CNNtention, Bảng 1](https://arxiv.org/html/2412.11657v1#S4.SS1) · [SimAM, §4.1](https://proceedings.mlr.press/v139/yang21o/yang21o.pdf)

## Phương pháp và mức độ chắc chắn

Nghiên cứu theo tên chính xác của paper, tiếp đến các nhánh ResNet cho CIFAR, attention theo kênh và vị trí, so sánh nhiều lần chạy, và self-attention có vị trí tương đối. Pane Luna qua Herdr rà soát độc lập và đề xuất SimAM. Phiên điều phối đối chiếu toàn văn, bảng gốc, trang dataset và cấu hình tác giả. Phiên này dùng công cụ tìm kiếm web sẵn có vì Firecrawl và Exa chưa được kết nối. Độ tin cậy cao đối với số trong bảng và split chính thức, trung bình đối với khả năng lặp lại đúng từng hàng của CNNtention. Khả năng đạt điểm hoặc thời gian tương tự trên CPU cục bộ cần đo thực nghiệm.
