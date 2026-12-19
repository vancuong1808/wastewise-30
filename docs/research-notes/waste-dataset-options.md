# Khảo sát dataset rác thải cho bài toán ít nhãn hơn

Kiểm chứng ngày 19/12/2026. Đây là khảo sát nguồn và thống kê chỉ đọc: chưa tải kho ảnh mới, chưa đổi nhãn/split, chưa train và không thao tác các phiên Colab. Số từ trang công bố được phân biệt với số ảnh đã kiểm kê trực tiếp.

**Đề xuất:** khảo sát Garbage Dataset của D.Waste cho hướng khoảng 10 nhãn; dùng RealWaste để nghiên cứu bối cảnh rác thực; xem TrashIVL như ứng viên có nền đời thực nhưng cần làm rõ quyền ảnh. Đồng thời nên thử **gộp nhãn** của bộ hiện tại trước khi bỏ các lớp ít ảnh: một phương án 8 nhóm giữ đủ **10.445 ảnh đang sử dụng**, thay vì chỉ còn 4.148 ảnh khi giữ 10 lớp nhiều mẫu nhất. Chưa có bằng chứng thực nghiệm rằng các lựa chọn này giảm quá khớp cho ResNet viết tay, khởi tạo ngẫu nhiên của dự án.

**Các bộ đáng khảo sát**

| Dataset / nguồn gốc | Quy mô có căn cứ | Bối cảnh và độ phù hợp | Giấy phép / điều chưa kiểm chứng |
|---|---|---|---|
| [Garbage Dataset / D.Waste trên Kaggle](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2) | Paper 2026 và tổng bảng tác giả: **12.259 ảnh, 10 lớp**; 453–1.892 ảnh/lớp | Ứng viên chính cho mục tiêu ít nhãn hơn và nhiều mẫu mỗi nhãn. Nguồn ảnh trộn kho công khai, ứng dụng và cộng đồng; không phải tất cả đều cùng kiểu nền | [Trang tác giả](https://www.dwaste.live/dataset/) ghi CC BY-SA 4.0, tức ghi công và chia sẻ cùng giấy phép; metadata Kaggle hiện ghi MIT. Phạm vi hai giấy phép chưa được làm rõ. Chưa tự đếm archive hay đối chiếu trùng với dự án |
| [RealWaste, UCI](https://archive.ics.uci.edu/dataset/908/realwaste) và [repo tác giả](https://github.com/sam-single/realwaste) | **4.752 ảnh, 9 lớp**; 318–921 ảnh/lớp | Ảnh tại cơ sở tiếp nhận rác, có biến dạng và lẫn bẩn; hợp nghiên cứu phân phối rác thực nhưng tổng số ảnh nhỏ hơn bộ đang dùng | UCI ghi CC BY 4.0; tác giả ghi **CC BY-NC-SA 4.0**, có điều kiện phi thương mại và chia sẻ cùng giấy phép. Không coi là nguồn quyền mở đã thống nhất. Bộ hiện tại đã có ảnh RealWaste |
| [TrashIVL, repo tác giả](https://github.com/0815LHL/TrashIVL) | **10.040 ảnh**, có **5 nhóm lớn hoặc 12 nhãn nhỏ** | [Paper gốc](https://www.mdpi.com/1424-8220/24/19/6434) chọn ảnh có nền như sàn, cỏ, đường; loại ảnh không có nền. Khớp mối lo về ảnh studio | Tổng hợp nhiều dataset cũ và cắt đối tượng từ một số tập phát hiện. Chưa thấy LICENSE riêng ở root repo; quyền từng nguồn và mức giao thoa chưa kiểm chứng. Không tự động dùng giấy phép bài báo làm giấy phép ảnh |
| [Garbage Classification 12 classes, Mostafa Abla](https://www.kaggle.com/datasets/mostafaabla/garbage-classification) | Trang tác giả công bố **15.150 ảnh, 12 lớp**; một số bản kiểm kê bên ngoài ghi 15.515, chưa tự kiểm đếm | Trộn ảnh web, TrashNet và bộ quần áo; nhiều ảnh đồ vật bình thường. Không có căn cứ đảm bảo cùng phân phối với rác thực | Metadata ghi quyền ảnh thuộc tác giả gốc, không phải giấy phép mở đồng nhất. Chưa ưu tiên nhập làm dữ liệu mới |
| [TrashNet, repo gốc](https://github.com/garythung/trashnet) | **2.527 ảnh, 6 lớp**; lớp trash chỉ 137 | Tác giả chụp vật trên nền bảng trắng. Hữu ích làm mốc tham khảo nhỏ, ít phù hợp mục tiêu tăng đa dạng nền | Repo ghi MIT và yêu cầu dẫn nguồn. Quy mô nhỏ hơn bộ hiện tại |
| [Waste Classification, techSash](https://github.com/techSash/Waste-classification) / [Kaggle](https://www.kaggle.com/datasets/techsash/waste-classification-data) | README tác giả: **22.564 train + 2.513 test = 25.077 ảnh**, chỉ **2 nhãn** organic/recyclable | Nhiều ảnh nhưng bài toán rất thô, không đáp ứng trực tiếp mục tiêu khoảng 10 loại vật phẩm | Thu từ web; tác giả cho dùng kèm ghi nguồn nhưng chưa có bằng chứng quyền ảnh từng file. Giấy phép repo code không tự chứng minh quyền toàn bộ ảnh |

Với Mostafa, [bản Enhanced của Hubert Hamelin](https://www.kaggle.com/datasets/huberthamelin/garbage-classification-labels-corrections) công bố 15.870 ảnh/12 lớp, sửa nhãn và bớt trùng nhưng vẫn kế thừa nguồn cũ và thêm ảnh web. Nó chưa giải quyết được quyền nguồn hay vấn đề độc lập với dữ liệu hiện tại.

**Làm rõ Garbage Dataset, ứng viên chính**

Đã đọc [paper gốc 2026, mục 3.2 và Hình 4](https://journals-sol.sbc.org.br/index.php/jbcs/article/download/7774/4076): 12.259 JPEG; Original, Standardized_256 và Standardized_384 là các bản của **cùng ảnh**, không phải ba tập ảnh độc lập. Bối cảnh pha trộn; ảnh ứng dụng thường được hướng dẫn chụp với nền trung tính. Các mốc kết quả trong paper dùng trọng số học trước từ ImageNet, không phải train từ đầu.

[API metadata công khai của Kaggle](https://www.kaggle.com/api/v1/datasets/view/sumn2u/garbage-classification-v2), kiểm tra trực tiếp, trả version **12**, cập nhật **23/02/2026**, khoảng **1,17 GB**. Đoạn mô tả nói **13.348**, nhưng các số theo lớp cộng thành **12.259**, khớp paper và [website tác giả](https://www.dwaste.live/dataset/). Vì vậy không dùng con số gần 20.000 từ các phiên bản/bài viết cũ để mô tả bản hiện tại; số file trong archive vẫn cần kiểm kê.

| Nhãn GD | Số ảnh công bố |
|---|---:|
| Metal | 930 |
| Glass | 1.736 |
| Biological | 699 |
| Paper | 1.336 |
| Battery | 756 |
| Trash | 453 |
| Cardboard | 1.411 |
| Shoes | 1.449 |
| Clothes | 1.892 |
| Plastic | 1.597 |
| **Tổng** | **12.259** |

Ưu tiên kiểm kê **một bản Original**, không cộng số file của cả ba kích thước. Việc có trên Kaggle và đã được tác giả làm sạch chưa thay thế kiểm tra gần trùng, nhãn và giấy phép cho lần dùng này.

**Mối lo lệch phân phối có bằng chứng**

Trong [paper RealWaste, Bảng 4](https://www.mdpi.com/2078-2489/14/12/633), Inception V3 học từ tập DiversionNet gồm vật phẩm sạch đạt **49,69%** trên bài kiểm tra rác thực, còn học từ RealWaste đạt **89,19%**. Các mô hình dùng trọng số ImageNet và cùng bài kiểm tra rác thực trong nghiên cứu đó. Đây là bằng chứng về ảnh hưởng của bối cảnh thu ảnh, không phải mức cải thiện dự báo cho ResNet từ đầu của dự án; cũng không phải so sánh được kiểm soát chỉ theo lượng ảnh.

Thiếu mẫu có thể góp phần gây quá khớp — học rất tốt ảnh train nhưng kém trên ảnh chưa thấy. Tuy nhiên dữ liệu thêm cần mang biến thiên hữu ích: đồ vật khác nhau, nền khác nhau và cách chụp phù hợp. Thêm ảnh cùng vật ở nhiều kích thước không tăng lượng quan sát độc lập. Giảm số nhãn cũng làm nhiệm vụ dễ hơn, nên điểm tăng sau gộp nhãn chưa đủ chứng minh đã chữa được quá khớp.

**Phương án tận dụng dữ liệu hiện có**

Đếm trực tiếp từ `results/upgrade-resnet50/cosine100-seed42-123/split.csv`, giữ nguyên các đường dẫn và nhóm ảnh đã chia. Bảng sau là **đề xuất thống kê**, chưa áp dụng vào dữ liệu:

| Nhóm đề xuất | Train | Val | Test | Tổng |
|---|---:|---:|---:|---:|
| Nhựa: các chai, hộp, túi, nắp, ống hút, dao thìa nhựa | 2.295 | 373 | 366 | 3.034 |
| Giấy: giấy văn phòng, báo, tạp chí, cốc giấy | 1.246 | 155 | 152 | 1.553 |
| Hữu cơ: thức ăn thừa, vỏ trứng, bã cà phê, túi trà | 973 | 167 | 170 | 1.310 |
| Kim loại: các lon thực phẩm/nước uống và bình xịt | 947 | 152 | 150 | 1.249 |
| Quần áo và giày dép | 885 | 75 | 76 | 1.036 |
| Thủy tinh: chai đồ uống, lọ thực phẩm, lọ mỹ phẩm | 714 | 136 | 131 | 981 |
| Bìa: hộp bìa và bao bì bìa | 545 | 59 | 61 | 665 |
| Xốp: cốc và hộp xốp | 466 | 76 | 75 | 617 |
| **Tổng, 8 nhóm** | **8.071** | **1.193** | **1.181** | **10.445** |

Nếu giữ riêng quần áo và giày dép thì thành **9 nhóm**, vẫn giữ toàn bộ ảnh. Đây là nhóm vật phẩm thị giác; cần chốt quy tắc cho vật liệu hỗn hợp như cốc giấy và túi trà. Nhãn “plastic” ở dataset khác có thể bao gồm cả xốp, nên chưa thể ghép nhãn hàng loạt theo tên. Battery và Trash của GD cũng không có nhãn tương đương trực tiếp trong phương án 8 nhóm này.

315 ảnh external2 chưa nằm trong bảng. Nếu toàn bộ qua được bộ chia tập hiện tại, số sử dụng tối đa sẽ là 10.760, nhưng không coi đó là số đã tích hợp.

**Các tập lớn có thể gây hiểu nhầm khi ghép**

- [TrashBusters/combined](https://huggingface.co/datasets/TrashBusters/combined) công bố **29.849 ảnh/6 lớp**, nhưng card và bảng xem trước cho thấy có nguồn **alistairking/household_garbage** của dự án. Không lấy toàn bộ làm ảnh mới rồi giữ val/test cũ. Bảng xem trước còn ánh xạ `styrofoam_food_containers` sang paper, khác quy tắc xốp đề xuất ở trên. Cần kiểm tra cả ảnh và quy tắc nhãn.
- [TrashBox gốc](https://github.com/nikhilvenkatkumsetty/TrashBox) công bố 17.785 ảnh/7 lớp; [paper](https://fruct.org/publications/volume-31/fruct31/files/Kum.pdf) mô tả thu từ Google/Bing. Quyền ảnh từng file và mức trùng với dự án chưa được xác minh; không xem toàn bộ là dữ liệu mới sạch.
- Manifest external hiện tại đã nhận **746 ảnh nguồn RealWaste**, **339 TrashBox**, **192 TACO**, **89 garbage12**; các số này được đếm tại chỗ từ các dòng keep/relabel của `external_manifest_v2.csv`. Vì vậy các nguồn này không độc lập hoàn toàn với bộ đang dùng. Nếu lập bộ kiểm tra RealWaste riêng cho mô hình đã học bộ hiện tại, phải loại phần giao thoa trước.

**Cách kiểm chứng trước khi chọn**

1. Chốt bài toán 8 hoặc 9 nhóm, chỉ ghi bảng ánh xạ mới, giữ nguyên bản 30 lớp. Với cùng đường dẫn val/test, so sánh các thí nghiệm **trong cùng hệ nhãn mới**; không so trực tiếp accuracy 8 nhóm với accuracy 30 lớp để kết luận mô hình tốt hơn.
2. Kiểm kê metadata của GD và làm rõ phạm vi giấy phép; lấy mẫu cân theo lớp để xem vật thể, nền và độ chắc nhãn. Chưa thể hứa ghép đủ 12.259 ảnh mới vào dự án.
3. Chỉ dùng một ảnh gốc cho mỗi nhóm trùng/gần trùng. Đối chiếu mọi nguồn mới với toàn bộ dữ liệu cũ; mọi ảnh nối tới val/test bị chặn khỏi train. Giữ nguồn thu và nhóm ảnh để tránh chia các bản cùng ảnh sang nhiều tập.
4. Một thí nghiệm nhỏ trên ResNet-18: bản 8/9 nhóm chỉ dùng dữ liệu hiện tại so với bản cộng thêm ảnh mới đã lọc, cùng khởi tạo, lịch học và tổng epoch. Một lần chạy chỉ để thăm dò; nếu có tín hiệu tốt thì kiểm chứng ba khởi tạo ngẫu nhiên. Chọn cấu hình bằng val, giữ test cho đánh giá cuối. Theo dõi macro-F1 — trung bình chất lượng F1 của từng lớp — và khoảng cách train/val.
5. Đánh giá thêm trên nguồn/bối cảnh được giữ riêng, không chỉ chia ngẫu nhiên mọi ảnh của mọi nguồn vào cả ba tập. Mục tiêu là giảm lỗi trên ảnh chưa thấy và bối cảnh dự định dùng, không chỉ thu hẹp khoảng cách train/val bằng cách làm giảm điểm train.

Hiện chưa kiểm chứng: tổng ảnh mới độc lập có thể giữ lại; số ảnh thực trong archive GD; quyền ảnh từng file ở các bộ tổng hợp; mức khớp với ảnh người dùng sẽ chụp; hiệu quả với ResNet-18/34/50 viết tay từ đầu. Không thay đổi dataset, notebook, split hay phiên train trong khảo sát này.
