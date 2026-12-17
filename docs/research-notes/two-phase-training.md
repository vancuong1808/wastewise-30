# Train hai đợt có hơn một đợt không?

Ngày kiểm tra: 14/12/2026. Phạm vi: nghiên cứu có mục tiêu, đọc paper gốc và dữ liệu repo; không train, không sửa code, không gửi Kaggle, không commit/push. Các lịch dưới đây là **đề xuất chưa chạy**, không phải kết quả WasteWise-30.

## 1. Trả lời trực tiếp và ba cách có thể được nhắc tới

**Không có bảo đảm rằng lấy best checkpoint rồi train tiếp sẽ tốt hơn.** Nếu giữ nguyên toàn bộ trạng thái và cùng lịch, việc chia một lần chạy thành hai đoạn chỉ là cách tổ chức công việc. Nếu nạp riêng weights rồi tạo optimizer mới, hoặc đổi LR/augmentation/resolution, đó đã là một thuật toán khác. Nếu cộng thêm epoch, kết quả tốt hơn chưa chứng minh lợi ích của việc chia đợt.

Không đủ thông tin để biết chính xác “ba cách” người dùng nhớ. Ba họ hợp lý nhất là:

1. **Khám phá lại bằng LR:** CLR/SGDR tăng LR rồi hạ lại; có thể lấy snapshot để ensemble. Đây thường là tiếp tục từ weights hiện tại, không rollback về best validation.
2. **Tinh chỉnh sau hội tụ:** lấy checkpoint tốt, LR thấp hơn, có thể chỉnh resolution/crop/augmentation. FixRes là ví dụ có mục đích rõ ràng; không phải bằng chứng mọi lần train lại đều cải thiện.
3. **Lấy đại diện tốt hơn cho vùng nghiệm:** SWA/EMA hoặc ensemble các snapshot. Trung bình weights và trung bình dự đoán là hai phép toán khác nhau. SAM là cách đổi mục tiêu tối ưu để tìm lân cận loss thấp, không phải mặc định một quy trình hai đợt.

One-cycle thuộc họ lịch LR nhưng tăng rồi giảm trong **một** chu kỳ; warmup là đoạn đầu ổn định; LR finder chỉ là phép dò. Không kỹ thuật nào cần dừng notebook rồi mở lại để có tác dụng.

## 2. Những gì repo thực sự cho biết

Nguồn tại chỗ: [kết quả](../results.md), [generator notebook](../../training/make_clean_notebook.py), [notebook hiện tại](../../training/waste30-clean-resnet.ipynb), [history 80 epoch](../../results/benchmark-80ep/), [history 20 epoch](../../results/benchmark-20ep/). Đã đọc các cell cấu hình, transforms, EMA, optimizer/scheduler và checkpoint; đọc CSV bằng `csv.DictReader`, tìm argmax `val_macro_f1`, không dùng đường test để chọn đề xuất.

- Train/val/test = 8.071/1.193/1.181; ResNet tự viết, từ đầu; batch **128 tổng**, DataParallel khi nhiều GPU, drop_last train; 63 update/epoch (8.064 ảnh được dùng mỗi epoch), 5.040 update/80 epoch.
- AdamW LR 1e-3, WD 0,05, không decay BN/bias; warmup tuyến tính 5 epoch theo update rồi cosine về 0. Cross-entropy có trọng số lớp 1/√n và smoothing 0,1. AMP; crop 224 từ ảnh cache native 256; RandomResizedCrop scale 0,6–1, flip, TrivialAugmentWide, erasing 0,15. Eval center crop 224.
- EMA decay trần 0,998, có ramp theo số update; code EMA trung bình cả floating buffers, copy integer buffers. Best chọn bằng val macro-F1 của EMA. **Checkpoint không có raw model, optimizer moments, scheduler, scaler, RNG hoặc số update EMA.** Epoch metadata không khôi phục được những trạng thái đó.
- Đường train accuracy là EMA trên **tập con core train cố định**, không augmentation; train objective lại là loss có augmentation/smoothing/trọng số. Vì thế không so trực tiếp train objective với val CE; khoảng cách accuracy vẫn là dấu hiệu đáng điều tra, không chứng minh được sharp minima.
- Theo docs/results: train ~97–98%, val F1 R18 69,5±0,4; R34 69,9±0,5; R50 73,0±0,5. Dữ liệu ít/domain shift hoặc nhãn khó là các giả thuyết; chưa có đo Hessian hay can thiệp chứng minh nguyên nhân.

| Model | Best epoch seed 42 / 123 / 777 | Best val F1 (%) tương ứng | Mức best trừ epoch 80 (điểm %) |
|---|---|---|---|
| R18 | 65 / 79 / 75 | 69,561 / 69,094 / 69,843 | 0,169 / 0,109 / 0,002 |
| R34 | 75 / 65 / 63 | 69,627 / 70,431 / 69,746 | 0,473 / 0,225 / 0,493 |
| R50 | 61 / 80 / 72 | 72,985 / 72,485 / 73,381 | 0,698 / 0 / 0,500 |

Các run 20 epoch đạt best tại 19–20, dùng warmup 2 thay vì 5: đây là dấu hiệu ngân sách ngắn chưa đủ, **không** là ablation chia đợt. Các run 80 còn cải thiện muộn nhưng best/last chênh nhỏ; chưa có dữ liệu cho thấy 80+20 sẽ tăng rõ. Notebook hiện có patience 20; docs ghi được thêm sau các run và không đổi kết quả chín run này.

### Resume và fine-tune phải gọi đúng tên

Resume chính xác cần raw weights + optimizer + scheduler + AMP scaler + EMA weights/update counter + RNG/data-order state + cấu hình. Best EMA và optimizer của raw weights cùng epoch cũng không tạo thành trạng thái resume nhất quán. Nạp EMA rồi tạo AdamW mới là **fine-tune từ EMA, reset optimizer**; reset làm đổi chuẩn hóa gradient và bias correction, không chỉ LR. Kết quả này không đo riêng tác dụng restart scheduler. Với checkpoint hiện có chỉ làm được nhánh fine-tune ấy; muốn đối chứng resume phải có lần chạy mới lưu đầy đủ trạng thái. Không đề nghị thay file trong nhiệm vụ này.

## 3. Hình ảnh thung lũng loss: trực giác và giới hạn

Hãy coi mỗi điểm trên bản đồ là toàn bộ vector weights, chiều cao là training loss. Thung lũng hẹp có loss tăng nhanh theo một số hướng; vùng rộng có nhiều điểm lân cận giữ loss thấp. Bản vẽ sau chỉ là lát cắt minh họa, không phải landscape đã đo của ResNet rác:

```text
loss
 ^       hẹp                     rộng
 |      /  \                  /      \
 |  ___/    \___          ___/        \___
 |              \________/
 +----------------------------------------> một hướng trong không gian weights
```

LR nhỏ giống bước ngắn, dễ tinh chỉnh gần vị trí hiện có nhưng có thể không đi đủ xa. LR lớn và nhiễu minibatch có thể đưa quỹ đạo ra khỏi vùng hẹp, cũng có thể làm loss nổ. Hạ LR giúp ổn định cuối hành trình. Warmup tăng bước dần khi đặc trưng/thống kê đầu train đang đổi nhanh; **không nên mô tả warmup là công cụ thoát cực tiểu**. Restart tăng bước trở lại để khám phá; không chứng minh đã sang một basin khác. SGDR thực nghiệm và bằng chứng warmup được nêu trong bảng dưới.

Trung bình weights có thể đặt nghiệm vào giữa vùng quỹ đạo đang dao động thay vì sát rìa. SWA có lát cắt loss và kết quả thực nghiệm hỗ trợ cách hiểu này; SAM chủ động giảm loss xấu nhất trong lân cận. Tuy nhiên trung bình hai nghiệm ở xa hoặc hoán vị neuron có thể đi qua vùng loss cao. Training loss thấp không bảo đảm validation loss/F1 tốt; dữ liệu khác phân phối còn có landscape đánh giá khác. [SWA, §3 và Fig.1–3](https://arxiv.org/pdf/1803.05407), [SAM, §2](https://arxiv.org/pdf/2010.01412).

**Phản biện thiết yếu:** Dinh và cộng sự chỉ ra có thể scale các lớp ReLU đối nghịch, giữ nguyên hàm dự đoán nhưng làm Hessian/sharpness lớn tùy ý (§4.2, Theorem 4). Vì thế “phẳng ⇒ generalize tốt” không là định luật bất biến theo tọa độ. Ảnh loss 2D, độ cong Euclid và chuyện “thoát thung lũng xấu” là mô hình giải thích có giới hạn; ở dự án này chưa đo chúng. Không suy ra train 98% tức đang ở sharp minimum. [Sharp Minima Can Generalize For Deep Nets, Dinh et al., 2017](https://arxiv.org/pdf/1703.04933).

## 4. Đối chiếu từng kỹ thuật với paper gốc

Số dưới đây giữ đúng metric/dataset của paper: error càng thấp càng tốt, accuracy càng cao càng tốt; không đổi chúng thành macro-F1 kỳ vọng trên rác. “Cùng epoch” chưa chắc cùng GPU time, update hoặc chi phí tuning.

| Kỹ thuật | Cơ chế; bằng chứng paper và con số đã đọc | Điều kiện, công bằng và rủi ro | Mức hợp với WasteWise-30 |
|---|---|---|---|
| Warmup + LR decay/cosine | Khởi động bước nhỏ rồi giảm để hội tụ. Goyal et al., **Accurate, Large Minibatch SGD** (2017), Table 1: R50 ImageNet batch 8k, no warmup error 24,84±0,37%; gradual warmup 23,74±0,09%; batch 256 baseline 23,60±0,12%. [Paper](https://arxiv.org/pdf/1706.02677) | Bằng chứng warmup trong SGD large batch, không khẳng định luôn cần 5 epoch AdamW. Cosine không đồng nghĩa restart. | **Đã có**; giữ làm đối chứng. Không tính như phát minh hai đợt mới. |
| Linear LR scaling khi đổi batch | Goyal: B→kB, LR→kLR, xấp xỉ gom k bước SGD khi gradient ít đổi; ImageNet tới batch 8.192 giữ accuracy gần baseline, batch 16k error lên 24,79% (Fig.3). [Paper §2–5](https://arxiv.org/pdf/1706.02677) | Có warmup, giới hạn critical batch; không phải quy tắc tự động cho AdamW. LR×2 có thể bất ổn. | Không ưu tiên accuracy trên T4; thử 128→256/LR 1e-3→2e-3 chỉ như ablation riêng nếu throughput tăng và vừa VRAM. |
| Tăng batch thay giảm LR | **Samuel L. Smith** et al., **Don't Decay the Learning Rate, Increase the Batch Size** (2018): giữ noise scale xấp xỉ η(N/B−1), thay LR decay bằng tăng B; có SGD, momentum, Nesterov và Adam; đạt R50 ImageNet val accuracy 76,1% dưới 30 phút. [Paper](https://arxiv.org/pdf/1711.00489) | Cùng epoch, **ít update hơn**, cần song song phần cứng để nhanh; không hứa accuracy cao hơn. Không phải cùng tác giả Leslie Smith. | B128→256/512 cho 63→31/15 update mỗi epoch do drop_last. AdamW decay và EMA theo update cũng đổi; accumulation không tạo speedup đa GPU hay BN batch lớn tương đương. Không phải ưu tiên. |
| CLR: tăng rồi giảm LR lặp lại | Leslie N. Smith, **Cyclical Learning Rates** (2017), Fig.1: CIFAR-10 đạt 81,4% trong 25k thay 70k iteration; không phải benchmark WasteWise. [Paper](https://arxiv.org/pdf/1506.01186) | Cần biên LR phù hợp, chu kỳ đủ dài; tăng LR có thể phá features đã học; tốt hơn fixed LR không chứng minh tốt hơn warmup cosine đã tune. | Đáng thử một chu kỳ bổ sung nhỏ, không mặc định reset AdamW hay rollback. |
| LR range test / LR finder | Cũng paper CLR, §3.3: tăng LR trong vài epoch để nhận diện khoảng hữu ích trước khi loss mất ổn định. [Paper](https://arxiv.org/pdf/1506.01186) | Là phép đo, không một phương pháp tăng accuracy độc lập. Run dò làm thay weights/BN/optimizer; phải bỏ trạng thái dò và khởi tạo lại. EMA trễ có thể che divergence. | Hữu ích trước khi chọn peak AdamW mới; chỉ training loss và val, không test; tính chi phí dò vào tuning budget. |
| One-cycle / super-convergence | Smith & Topin, **Super-Convergence** (2018), Fig.1: R56 CIFAR-10 92,4%/10k iteration so với 91,2%/~80k. Một lần tăng tới LR lớn, giảm rồi có đuôi LR rất nhỏ. [Paper](https://arxiv.org/html/1708.07120v3) | Đây là lợi ích tốc độ trong recipe cụ thể, không ablation cùng 80 epoch của dự án. LR cao regularize nên phải cân bằng WD/augmentation; không chép LR SGD sang AdamW. | Có triển vọng nhưng **chưa kiểm chứng** với WD 0,05 + smoothing + TAW + EMA. Không đưa vào lượt thử tối thiểu. |
| Disciplined approach to hyperparameters | Leslie Smith (2018), Table 1: mạng 3 lớp CIFAR-10/25 epoch, momentum cyclic 0,95→0,85 đạt 81,3±0,1%, constant 0,95 đạt 81,2±0,2%; constant 0,85 đạt 79,5±0,1%. [Paper](https://arxiv.org/pdf/1803.09820) | Tinh chỉnh LR/batch/momentum/WD liên hệ nhau; không phải bằng chứng cyclic momentum luôn hơn constant tốt. Beta1 AdamW không thể thay bằng momentum SGD mà giữ mọi diễn giải. | Dùng nguyên tắc dò có kỷ luật và cân bằng regularization; chưa có bằng chứng chọn chính xác WD/LR nào cho rác. |
| SGDR warm restart | Loshchilov & Hutter (2017): cosine rồi tăng LR, tiếp tục weights; §4.2 error ~4% C10/~20% C100 sớm hơn default 2–4 lần; nhưng T=200 một chu kỳ tốt nhất kết quả cuối trong so sánh ấy. [Paper](https://arxiv.org/pdf/1608.03983) | Restart LR không cần reset weights/optimizer. Số 3,14%/16,21% trong abstract là **ensemble 16 run × 3 snapshot**, không single run. | Ưu tiên thử restart nhỏ nếu cần; EMA có thể làm mờ chuyển pha. Không coi restart lớn là phương thuốc cho thiếu dữ liệu. |
| Snapshot ensemble | Huang et al. (2017), Table 1: DenseNet-100 CIFAR-100 error 19,25→17,41%; cùng iteration trong nhóm. Cuối mỗi cycle lưu model, trung bình softmax. [Paper](https://arxiv.org/pdf/1704.00109) | Bằng chứng công bằng training budget khá rõ, nhưng suy luận/storage tăng theo số snapshot. Có trường hợp yếu hơn single model; cần đa dạng lỗi. | Hợp nếu chấp nhận 2–3 lần inference. Chỉ có best EMA mỗi seed hiện tại chưa đủ tái tạo snapshot theo cycle. |
| SWA / trung bình checkpoint | Izmailov et al. (2018), Table 1: R164 CIFAR-100 cùng 150 epoch accuracy 78,49±0,36→79,77±0,17%. Trung bình đều weights từ pha LR cố định/cyclic; §3.2 cập nhật lại BN. [Paper](https://arxiv.org/pdf/1803.05407) | ImageNet 76,15→76,97 dùng **thêm 10 epoch** nên không phải bằng chứng miễn phí. Average nhiều checkpoint cuối cosine sát nhau có thể chẳng thêm gì; tránh average các seed độc lập. | Chi phí inference một model, đáng cân nhắc sau cùng; cần so với EMA đã có, BN recalibration chỉ dùng train, không val/test. Không trung bình lồng EMA rồi gọi là SWA chuẩn. |
| EMA | Tarvainen & Valpola, **Mean Teacher** (2017): EMA teacher và consistency; Table 2 CIFAR-10/4k nhãn error 12,31±0,28 so với supervised 20,66±0,57. [Paper](https://arxiv.org/pdf/1703.01780) | **Không** là ablation EMA inference: cả hai có EMA eval; lợi ích bao gồm semi-supervised consistency. Không dùng số đó để quảng bá EMA đơn thuần. | **Đã có** decay 0,998; thêm một EMA không có cơ sở. Khi batch đổi, số ảnh trong cửa sổ EMA đổi; cần log rõ. |
| SAM | Foret et al. (2021), Table 2: R50 ImageNet 200 epoch error 22,3±0,1→21,4±0,1; hai lượt gradient để giảm max loss lân cận, ρ=0,05, SGD batch 4.096. [Paper](https://arxiv.org/pdf/2010.01412) | Cùng epoch nhưng gần gấp đôi gradient work; cần xử lý BN/AMP và chọn ρ, không tự đổi sang AdamW rồi hứa cùng gain. | Hợp giả thuyết generalization khi train cao nhưng đắt. Xếp sau ablation rẻ; phải thêm đối chứng cùng GPU giờ. |
| Fine-tune LR thấp | Giữ features, bước nhỏ để chỉnh; chưa xác minh được paper chứng minh **chỉ reload best EMA + reset AdamW**, cùng tổng epoch, luôn hơn warmup cosine cho bài này. | Có thể cải thiện tối ưu hoặc mất regularization rồi overfit; LR gần 0 chỉ đứng yên. “Best” chọn từ nhiều epoch tạo selection bias. | Rẻ, trực tiếp trả câu hỏi, cần thử có đối chứng; không hứa gain. |
| Fine-tune resolution kiểu FixRes | Touvron et al. (2019): sửa lệch kích thước vật/activation giữa random crop train và center crop test. Table 2: R50 train224/test384 đạt 79,1%; 79,8% có **CutMix**. [Paper](https://arxiv.org/pdf/1906.06423) | Recipe initial120 + fine-tune60 epoch, không miễn phí và không tách gain chia đợt. Chỉnh classifier/BN cuối; không đồng nghĩa mọi full-network high-res fine-tune. | Đáng khảo sát sau: cache native256 nên upscale384 không khôi phục chi tiết mất; muốn high-res thật phải đọc lại nguồn. Đầu tiên thử224→256; kiểm soát inference resolution. |
| Đổi augmentation; Mixup/CutMix | Mixup trộn ảnh/soft label; CutMix ghép vùng/label theo diện tích. CutMix Table 1 R50 ImageNet accuracy76,3→78,6%; gain chính xác +2,28 điểm (§1), inference không tăng. [Mixup](https://arxiv.org/pdf/1710.09412), [CutMix](https://arxiv.org/pdf/1905.04899) | Bằng chứng regularization từ đầu, **không** chứng minh tắt augmentation cuối luôn giúp. Ghép vùng có thể bỏ vật nhỏ; smoothing/weighted CE phải tương thích soft label. | Với khoảng cách train/val, đáng ưu tiên ablation riêng từ đầu hơn chỉ train lâu hơn. Không gộp cùng restart trong thử nghiệm đầu. |

## 5. Khuyến nghị và lịch thử cụ thể

### Ưu tiên thực tế

Giữ R18 làm phép sàng lọc rẻ, xác nhận trên R50 vì đây mới là baseline mạnh nhất. Bắt đầu **fine-tune LR thấp từ best EMA** để kiểm tra đúng thao tác người dùng hỏi; dùng thêm nhánh restart nhỏ để phân biệt “tinh chỉnh” và “khám phá lại”. Không đồng thời đổi batch, optimizer family, WD, augmentation và resolution. Độ tin cậy cho gain trên bộ rác hiện tại: **chưa có thực nghiệm**.

Đặt `cos(a,b,u)=b+(a-b)(1+cos(πu))/2`, u chạy từ 0 đến 1 theo update trong đoạn. Mọi lịch giữ B128, WD0,05, smoothing0,1, crop224, augmentation và EMA như baseline, trừ thay đổi được ghi rõ. LR ở bảng là peak/range theo update, không phải chỉ set một lần đầu epoch.

### Ablation tối thiểu trả câu hỏi “cùng tổng epoch”

Chọn tổng **100 epoch**, vì đã có 80-epoch best EMA để thử 80+20. Không so 80+20 riêng với 80 rồi kết luận thắng do hai đợt. Tắt early stopping trong thí nghiệm ngân sách cố định hoặc ghi rõ thực dùng; vẫn chọn checkpoint tốt nhất bằng val trên toàn bộ run.

| Nhánh | Epoch 1–80 | Epoch 81–100 | Câu hỏi trả lời |
|---|---|---|---|
| A: một đợt chuẩn | Warmup1–5 tới1e-3; cosine bắt đầu e6, **horizon100** | Cùng cosine về0 ở e100, không reload/reset | Đối chứng một lần train100, cùng tổng epoch |
| B: hai đợt LR thấp | Đúng recipe horizon80 hiện tại, chọn best EMA chỉ trong1–80 | Nạp best EMA vào model; AdamW mới; EMA mới từ cùng weights; e81–82 warmup tới1e-4, e83–100 cosine1e-4→1e-6 | Gói thao tác thực tế best EMA + reset + fine-tune có thắng A? |
| C: tùy chọn restart | Giống B, dùng chung kết quả pha1 | Cũng reset/khởi tạo như B; e81–82 warmup tới3e-4, e83–100 cosine3e-4→1e-6 | Chỉ khác B ở peak LR; đây là restart có ramp, **không gọi là SGDR nguyên bản** |

**Tối thiểu logic là A+B**, cùng seed42 trước. C là thêm20 epoch rẻ khi đã có B phase1, không bắt buộc. Best epoch trong1–80 có thể61 hay79 nhưng mọi epoch đã tính để tìm best vẫn tính vào budget80; không coi rollback tiết kiệm những epoch đã chạy. Pha2 xem thêm20 epoch dữ liệu, tổng thực chi100 chứ không `best_epoch+20`. Chọn best trên union pha1/pha2, giữ pha1 làm fallback. B/C giữ thứ tự dữ liệu pha2 giống nhau để so ghép cặp; seed, split và mọi checkpoint candidate phải log.

A có quỹ đạo LR1–80 khác B: đây là so **hai recipe100 epoch**, chưa cô lập tác dụng reload. Muốn biết nguyên nhân cần đối chứng D: chạy horizon80 rồi **last raw + toàn trạng thái** tiếp20 với ramp/cosine như B; và E: load best EMA với cùng LR nhưng thay reset/giữ trạng thái chỉ khi có một định nghĩa nhất quán. Không gắn optimizer raw vào EMA rồi gọi là giữ trạng thái. So D với B vẫn gồm last-vs-best và raw-vs-EMA; muốn tách riêng cần thêm nhánh load last EMA/reset, và best raw/full state. Chưa có các trạng thái ấy trong checkpoint hiện tại, nên **không thể kiểm chứng hậu nghiệm từ CSV**.

Nếu chỉ đủ ngân sách80: thay A bằng horizon80; B là60-epoch run riêng (warmup5, cosine horizon60) +20 như trên, chọn best trong1–60. **Không lấy best≤60 của run horizon80** rồi gọi là train60 chuẩn: LR khác và đã sử dụng thông tin về recipe dài. Thử60+20 kém có thể do pha đầu bị rút ngắn; không phủ định mọi hai đợt.

### Các thử nghiệm sau, chỉ mở khi có lý do

- **One-cycle100:** AdamW B128; e1–30 tăng1,2e-4→3e-3; e31–90 giảm3e-3→1,2e-4; e91–100 giảm tới1e-6. Trước đó LR finder1–3 epoch quét1e-6→1e-2, dừng khi loss không hữu hạn/tăng mạnh; discard trạng thái dò. Peak3e-3 chỉ là giả thuyết, giảm xuống biên an toàn do finder chỉ ra; chốt trước ba seed xác nhận. Giữ beta/WD ở thử đầu để đo recipe LR; nếu thất bại chưa phủ định super-convergence vì cân bằng regularization chưa được tune. Không tự gọi lịch này đã đạt super-convergence.
- **SGDR100:** warmup5; cosine e6–50 từ1e-3 tới1e-6; restart tại e51 về3e-4 rồi cosine tới1e-6 ởe100; giữ raw/optimizer/EMA, không rollback best. So với A100. Lưu snapshot cuối mỗi cycle; nếu ensemble, báo cả single và average softmax hai snapshot, inference×2. Peak nhỏ thứ hai là biến thể giảm biên, không bản sao recipe paper.
- **SWA80:** giữ baseline tới60; e61–80 raw AdamW LR1e-4 cố định, average raw weights đều mỗi epoch, BN recalibration bằng train không gradient. So với nhánh **cùng tailLR** đánh giá raw và EMA để tách lợi ích averaging khỏi LR. Đây là chuyển dụng từ bằng chứng SGD, chưa xác minh AdamW; không hứa hiệu ứng cộng với EMA.
- **Batch schedule:** để kiểm tra thay LR decay, e1–40 B128, e41–60 B256, e61–80 B512; sau warmup giữ LR1e-3, đối chứng stepLR1e-3→5e-4→2,5e-4 ở cùng mốc và B128. Cùng epoch nhưng update/WD/EMA khác; báo số update/ảnh thực thấy, BN per-device và GPU giờ; không tuyên bố thay được mọi cosine, nhất là đoạn về0 sẽ đòi batch vô hạn theo xấp xỉ.
- **Fine-tune256:** 80+20 như B nhưng crop/eval256, B128 nếu vừa VRAM, nếu không B64 và đối chứng224/B64; LR warmup2→1e-4 rồi cosine→1e-6, flip và crop scale giữ nguyên, không cùng lúc tắt TAW. Eval cả checkpoint pha1 ở256 trước fine-tune để tách gain do inference; giữ cùng preprocessing256 cho các đối chứng cuối. Đây là progressive resolution lấy cảm hứng FixRes, chưa tái tạo FixRes;384 chỉ sau khi có nguồn ảnh đủ độ phân giải.
- **Đổi augmentation:** một ablation100 riêng, chỉ tắt TAW e81–100 trong B, giữ crop/flip/erasing; nguy cơ overfit cao nên không ưu tiên. Mixup α0,2 từ đầu là giả thuyết rẻ hơn SAM; cần recipe soft-label/weighted loss được định nghĩa trước, không gộp gain cho hai đợt.
- **SAM:** nếu cần, thử SGD/SAM có đối chứng cùng optimizer, hoặc AdamW/SAM như chuyển dụng riêng; ρ0,05 là điểm xuất phát paper, không tối ưu đã biết. So80 epoch với baseline80 và thêm baseline ở cùng thời gian GPU thực đo; hai backward/update khiến “cùng epoch” không đủ công bằng.

## 6. Tiêu chí kết luận và GPU

Chọn theo **val macro-F1**, không test accuracy; lưu nguyên pha1 để pha2 không cải thiện thì giữ model cũ. Chốt nhánh sau seed42 chỉ là sàng lọc; xác nhận lại seeds42/123/777 ghép cặp. Nếu đã dùng seed42 để tune, ghi rõ và nếu có quota thêm seed mới; không mô tả ba seed như holdout tuning hoàn toàn độc lập.

Quy tắc thực dụng nhất quán docs/results: mean gain khoảng **≥2 điểm macro-F1**, thắng cả ba seed, không mất mạnh ở val `real_world`/lớp ít mẫu; báo từng seed và mean±std. Gain nhỏ hơn là tín hiệu cần thêm seed, không kết luận không có hiệu ứng. Ba seed ít để khẳng định ý nghĩa thống kê; có thể bootstrap ghép cặp theo **nhóm ảnh**, nhưng không thay cho biến thiên huấn luyện. Chọn threshold và số epoch/checkpoint candidate trước khi chạy; càng nhiều nhánh dò val càng dễ overfit val. Chỉ đánh giá test sau khi khóa recipe; notebook hiện có đường test mỗi epoch nên tránh xem nó khi quyết định.

| Hạng mục | R18 phút | R50 phút | Ghi chú |
|---|---:|---:|---|
| 80 epoch / seed | 38 | 85 | Số repo trên T4 |
| 20 epoch thêm | ~9,5 | ~21,25 | Ước lượng tuyến tính |
| 100 epoch / seed | ~47,5 | ~106,25 | Chưa đo100; I/O/eval có overhead |
| A+B100 từ đầu, 1 seed | ~95 | ~212,5 | Tổng200 epoch |
| A100 + B tail20 nếu có sẵn best80 | ~57 | ~127,5 | Chi phí mới; vẫn phải báo80 đã dùng trước |
| A+B100, 3 seed từ đầu | ~285 (4,75h) | ~637,5 (10,63h) | Chưa tính dò LR |
| C thêm20 trên cả3 seed | ~28,5 | ~63,75 | Dùng chung phase1 của B |

Lộ trình tiết kiệm: A+B seed42 R18 (~57 phút mới nếu checkpoint còn trên Kaggle), C tùy chọn+9,5 phút; chỉ chuyển nhánh có tín hiệu sang R50 ba seed. Trường hợp xác nhận A+B R50 có sẵn ba best80: ~382,5 phút mới; nếu không có checkpoint phải trả ~637,5 phút. Repo không chứa `.pt`, nên **khả năng tái sử dụng checkpoint chưa xác minh**. LR finder1–3 epoch R18 khoảng0,5–1,5 phút theo tốc độ cũ, chưa gồm khởi động. Crop256 tăng phần tính CNN xấp xỉ(256/224)²≈1,31 lần; không lấy đó làm benchmark wall time. SAM gần hai lần phần gradient; EMA/SWA không tăng số forward inference cuối, snapshot ensemble có tăng. Nếu Kaggle dùng hai T4/DataParallel, báo cả thời gian phiên và số GPU×giờ; giá trị trên kế thừa cách ghi phút của repo, chưa xác nhận billing theo một hay hai GPU.

## 7. Phạm vi kiểm chứng và cách truy vết

Đây là targeted literature review, không tìm hết mọi paper. Truy xuất web ngày14/12/2026 bằng các truy vấn tên CLR/super-convergence, SGDR/snapshot, batch scaling; sau đó mở trực tiếp full-text PDF/HTML arXiv liên kết ở từng hàng. ID để lặp lại: 1506.01186, 1708.07120v3, 1803.09820, 1608.03983, 1704.00109, 1706.02677, 1711.00489, 1803.05407, 2010.01412, 1906.06423, 1703.04933, 1703.01780, 1710.09412, 1905.04899. Endpoint full text là `https://arxiv.org/pdf/<ID>`; super-convergence dùng `https://arxiv.org/html/1708.07120v3`. Không dùng blog làm căn cứ số liệu.

Đã kiểm chứng: cơ chế/điều kiện và số liệu paper ở bảng; cấu hình/checkpoint và thống kê best-vs-last của repo. Chưa kiểm chứng: gain bất kỳ lịch đề xuất nào trên WasteWise; giá trị LR/ρ/WD tối ưu; landscape thực tế; tác dụng reset optimizer tách khỏi EMA/rollback; throughput batch lớn; high-resolution nguồn; availability checkpoint trên Kaggle. FixRes bản PDF có bất nhất resolution bản CutMix giữa Table2 và Appendix Table6, nên không chốt resolution cho con số79,8%. Mean Teacher là bằng chứng consistency semi-supervised, không thay thế ablation EMA thuần.

**Quyết định đề xuất:** thử A100 đối chiếu B80+20, batch128, LR pha2 peak1e-4; thêm C peak3e-4 nếu đủ khoảng10 phút R18. Nếu val không tăng ổn định, giữ best80 và ưu tiên dữ liệu/augmentation thay vì tiếp tục nối thêm các đợt. Không có căn cứ hiện tại để hứa “train hai lần chắc chắn tốt hơn một lần”.
