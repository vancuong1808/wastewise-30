# Tách nguồn ảnh ngoài cho R50 seed 42

Phân nhóm được chốt trước khi chạy. Đã xem mắt 185 ảnh train hiện có: 15 ảnh/nguồn với 12 nguồn, và toàn bộ 5 ảnh của commons_recovered. Chọn mẫu cố định bằng random.Random(20261219), luân phiên qua các lớp để tăng độ phủ; clothing_cc0 chỉ có một lớp, garbage12 hiện chỉ có hai lớp. Không thay thế ảnh ít bằng bản lặp để đạt 15.

**Tiêu chí:** real_like là ảnh rác/vật đã dùng trong bối cảnh thật, có mặt sàn, cỏ/đất, bàn hoặc dấu bẩn/biến dạng. studio_like là ảnh cô lập vật, nền sạch hoặc crop sản phẩm sát làm mất bối cảnh. Một nguồn có cả hai kiểu được ghi mixed và gán toàn bộ vào studio_like theo brief. Đây là proxy ở mức nguồn, không phải bộ nhãn scene chính xác cho từng ảnh.

Ảnh RealWaste có thể nằm trên sàn khá trơn nhưng là rác đã dùng ở nơi tiếp nhận; TACO có crop sát từ ảnh rác trong bối cảnh. Hai trường hợp này không được coi là ảnh catalogue chỉ dựa trên nền ít màu.

| Nguồn | Train | Xem / số lớp trong mẫu | Quan sát | Nhóm chạy | Lý do |
|---|---:|---:|---|---|---|
| clothing_cc0 | 177 | 15 / 1 | studio_like | studio_like | Quần áo thật trải trên sàn, giường hoặc treo trên tường; vật thể thường được chụp gọn với nền đơn giản. Xếp studio_like theo diện mạo ảnh, không khẳng định ảnh được chụp trong studio chuyên nghiệp. |
| commons | 63 | 15 / 10 | mixed | studio_like | Có cảnh cầm tay, bàn, đồ gia dụng nhưng cũng có lon/nắp/cốc và nhãn sản phẩm chụp gọn. Nguồn mixed được đưa toàn bộ vào studio_like để không lựa ảnh theo kết quả huấn luyện. |
| commons_balance | 211 | 15 / 15 | mixed | studio_like | Chồng thùng, túi rác ngoài phố và vật cầm tay xen với ảnh sản phẩm nền trắng, trang báo phẳng và bao bì sạch. Nguồn mixed nên đưa vào studio_like. |
| commons_recovered | 5 | 5 / 1 | mixed | studio_like | Chỉ có 5 ảnh train, đều là bã cà phê; đã xem toàn bộ thay vì lặp ảnh cho đủ 15. Chủ yếu là cận cảnh/bát trên nền sạch, có một cảnh mặt bàn thao tác; mixed vào studio_like. |
| garbage12 | 89 | 15 / 2 | mixed | studio_like | Có giày catalogue nền trắng và quần áo trên nền đơn giản, xen ít giày trên sàn/lát đường. Hai lớp hiện có là clothing và shoes; mixed vào studio_like. |
| openimages_balance | 49 | 15 / 3 | mixed | studio_like | Crop lon rất sát, nhiều khung gần như chỉ còn nhãn sản phẩm và ít bối cảnh. Một số ảnh còn kệ hàng hoặc bố trí lon trong nhà; nguồn mixed đưa vào studio_like. |
| openimages_labels | 138 | 15 / 12 | mixed | studio_like | Chai/lọ và trang giấy được chụp tách vật xen với cốc, túi mua hàng, túi trà trong bối cảnh. Nguồn mixed đưa vào studio_like. |
| phenomsg | 81 | 15 / 5 | mixed | studio_like | Ảnh bã cà phê/hộp xốp nền trắng xen với rác thực phẩm, nền đất bẩn và tay cầm vật. Có cả dấu ảnh stock; lượt này chỉ phân loại phong cách nguồn, không sửa lại tập ảnh; mixed vào studio_like. |
| realwaste | 127 | 15 / 4 | real_like | real_like | Rác đã dùng, biến dạng hoặc bẩn trên bề mặt sàn thu gom có kết cấu. Một số mảng sàn khá đơn giản nhưng vẫn là bối cảnh thu rác thật; xếp real_like. |
| realwaste_balance | 619 | 15 / 15 | real_like | real_like | Mẫu trải nhiều lớp, chủ yếu là rác nhàu/bẩn trên sàn tiếp nhận. Nền đôi lúc trung tính nhưng giữ dấu vết rác đã dùng và mặt sàn; xếp real_like. |
| taco | 192 | 15 / 15 | real_like | real_like | Rác trong cỏ, đất, bê tông hoặc bề mặt sinh hoạt; nhiều vật có dấu sử dụng. Có crop sát nhưng mẫu vẫn thể hiện rác trong bối cảnh, không thấy ảnh catalogue nền trắng trong mẫu; xếp real_like. |
| trashbox | 339 | 15 / 14 | mixed | studio_like | Sản phẩm nền trắng, ảnh stock và trang giấy sạch xen với chai ngoài đường hoặc đồ dùng trong cảnh thật. Nguồn mixed đưa vào studio_like. |
| warp | 25 | 15 / 3 | real_like | real_like | Chai nhựa và can chất tẩy bẩn/méo giữa rác công nghiệp, nền lộn xộn. Crop nhỏ và mờ nhưng vẫn thấy dấu vết sử dụng và rác xung quanh; xếp real_like. |

**Quy mô cố định sau leak guard:**

| Lượt | Core | Ảnh ngoài | Ảnh phục hồi/crop | Train thực | Val | Test |
|---|---:|---:|---:|---:|---:|---:|
| core | 5592 | 0 | 0 | 5592 | 1193 | 1181 |
| core+real | 5592 | 963 | 0 | 6555 | 1193 | 1181 |
| core+studio | 5592 | 1152 | 0 | 6744 | 1193 | 1181 |
| full, đối chứng đã có | 5592 | 2115 | 364 | 8071 | 1193 | 1181 |

Có 2116 external trong manifest đóng gói nhưng một ảnh clothing_cc0 bị leak guard loại, còn 2115 trong split train. Số ảnh phục hồi/crop thực dùng là 364 (151 stylized + 32 restored + 181 worn), thay vì 366 trước leak guard. External2 mới thu không thuộc các lần chạy này.

**Cách chạy:** WASTE30_TRAIN_SOURCES nhận full (mặc định), core, core+real, core+studio. Chỉ lọc trong variant_train, sau khi tính split và mean/std từ core; không lọc manifest trước khi chia. Các lượt đều tải bộ gốc đầy đủ, tạo split 8071/1193/1181 và fingerprint 66e614e382c1 giống nhau; selected-train.csv xác định tập thực đưa vào loader. Class weights vẫn tính bằng công thức sqrt_inv trên tập train được chọn.

R50 từ đầu, seed 42, batch128, AdamW LR1e-3 WD0.1, warmup5, cosine100, patience20, label smoothing0.1, EMA0.998, fp16, workers4, ARCH rỗng, SAM/MIX tắt. Không đổi validation/test hay thuật toán chia nhóm. Các kiến trúc và vòng fit không đổi.

**Giới hạn diễn giải:** số ảnh và phân bố lớp khác nhau giữa hai nhóm; một nguồn như clothing_cc0 chỉ bổ sung một lớp. Nhóm mixed khiến studio_like chứa cả ảnh đời thực. Vì vậy đây là thí nghiệm theo nguồn, chưa cô lập riêng hiệu ứng nền ảnh. Full còn chứa ảnh stylized/worn/restored nên không phải đối chứng thuần core+real+studio. default và real_world là thư mục nguồn core, không đồng nghĩa hoàn toàn studio và scene.

Chỉ một seed: khoảng ±2 điểm real_world là mốc sai số thăm dò theo brief, không phải khoảng tin cậy đã tính cho chênh lệch. Chọn checkpoint bằng val macro-F1; báo cáo test/default/real_world, không đổi phân nhóm theo test. Cùng tối đa 100 epoch nhưng số bước cập nhật và thời gian GPU khác nhau do số ảnh khác nhau.

Bằng chứng: [nhóm nguồn](../decisions/external_source_groups.csv), [quyết định từng mẫu](../decisions/external_source_sample_review.csv), [contact sheets](report/external-source-split/). Mọi mẫu đều lấy từ split train đã công bố tại results/upgrade-resnet50/cosine100-seed42-123/split.csv.
