# Phân tích lỗi hệ thống gợi ý thời trang đa phương thức

## 1. Tổng quan

- Số trường hợp có AP trung bình thấp được chọn: **25**.
- Số ảnh minh họa tạo được: **25/25**.
- Đối chiếu EfficientNet-B0, ResNet50, SBERT và CLIP multimodal (alpha=0.5).
- Nhãn bên dưới là gợi ý từ quy tắc tự động, cần người kiểm tra xác nhận nguyên nhân.
- Ground truth rule-based dùng category làm điều kiện riêng; chỉ đếm các thuộc tính được lưu trong ground_truth.pkl (mặc định color, material, style). Một ID xuất hiện ở nhiều mô hình chỉ được đếm một lần khi kiểm tra GT bỏ sót.
- Material được đọc từ metadata; các giá trị cũ có thể được sinh tự động và không phải chất liệu đã được xác minh.
- Script 07 dùng tên và mô tả làm truy vấn; script 06 còn bổ sung thuộc tính. Script 07 hiện tính cả query có relevant rỗng với AP=0, còn script 06 bỏ qua. Vì vậy hai điểm trung bình không so trực tiếp với nhau.

## 2. Phân bố nhãn gợi ý

| Nhãn | Số lượng | Tỷ lệ |
|---|---:|---:|
| IMAGE_EMBEDDING_FAILURE | 10 | 40.0% |
| TEXT_METADATA_FAILURE | 1 | 4.0% |
| FUSION_ALPHA | 0 | 0.0% |
| GROUND_TRUTH_FLAW | 0 | 0.0% |
| NEEDS_REVIEW | 14 | 56.0% |

![Phân bố nhãn](./figures/error_type_distribution.png)

## 3. Cách đọc nhãn

- **IMAGE_EMBEDDING_FAILURE**: ResNet AP<0.15, SBERT AP>0.3 và chênh lệch>0.2: gợi ý xem lại nhánh ảnh. Chênh lệch điểm không chứng minh nguyên nhân là ánh sáng, góc chụp hay mô hình.
- **TEXT_METADATA_FAILURE**: SBERT AP<0.15, ResNet AP>0.3 và chênh lệch>0.2: gợi ý xem lại nhánh văn bản. Cần kiểm tra truy vấn, xử lý từ và metadata để xác định nguyên nhân.
- **FUSION_ALPHA**: Trong các alpha đã thử, AP tốt nhất tăng hơn 0.1 so với alpha=0.5 trên query đang xét. Kết quả này chưa phải alpha tối ưu trên dữ liệu mới.
- **GROUND_TRUTH_FLAW**: Dấu hiệu không nhất quán giữa quy tắc GT đã lưu và tập relevant: ít nhất hai ID khác nhau thỏa quy tắc nhưng bị bỏ ngoài tập relevant. Chỉ kiểm tra điều này với GT rule-based.
- **NEEDS_REVIEW**: Chưa đủ bằng chứng xác định nguyên nhân; gồm query không có relevant, tập relevant rất lớn, một ID có dấu hiệu bị GT bỏ sót, hoặc điểm chưa đạt điều kiện chẩn đoán.

Nếu đồng thời có nhiều dấu hiệu, chương trình kiểm tra GT trước, sau đó chênh lệch ảnh/văn bản, rồi alpha. Một nhãn không loại trừ các nguyên nhân khác.

![Alpha thử nghiệm](./figures/alpha_tuning_distribution.png)

## 4. Chi tiết từng query

### Trường hợp #0 — query `prod_000051`

**Nhãn gợi ý: NEEDS_REVIEW**

- Số relevant theo ground truth: 0 item
- AP@10 - EfficientNet-B0: 0.000, ResNet: 0.000, SBERT: 0.000, CLIP(0.5): 0.000
- Nhãn gợi ý: NEEDS_REVIEW. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: Ground truth không có relevant cho query này. AP=0 chưa đủ để kết luận mô hình hoặc nhãn sai.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.2; mức tăng so với 0.5: +0.000.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=trouser, color=black, material=suede, style=casual

ID trong top-5 để đối chiếu:

- effnet: prod_000367, prod_000328, prod_000323, prod_000019, prod_000445
- resnet: prod_000367, prod_000230, prod_000632, prod_000328, prod_000227
- sbert: prod_000021, prod_000019, prod_000556, prod_000557, prod_000563
- clip_0.5: prod_000019, prod_000005, prod_000659, prod_000556, prod_000557

![Query prod_000051](./error_cases/error_case_00_needs_review.png)

### Trường hợp #1 — query `prod_000150`

**Nhãn gợi ý: NEEDS_REVIEW**

- Số relevant theo ground truth: 35 item
- AP@10 - EfficientNet-B0: 0.000, ResNet: 0.011, SBERT: 0.122, CLIP(0.5): 0.096
- Nhãn gợi ý: NEEDS_REVIEW. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: Chưa đạt điều kiện chẩn đoán rõ cho nhánh ảnh, văn bản, alpha hoặc ground truth; cần xem kết quả và nhãn thủ công.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.6; mức tăng so với 0.5: +0.030.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=shoes, color=gray, material=leather, style=casual

ID trong top-5 để đối chiếu:

- effnet: prod_000146, prod_000156, prod_000541, prod_000142, prod_000540
- resnet: prod_000146, prod_000142, prod_000540, prod_000079, prod_000104
- sbert: prod_000274, prod_000148, prod_000147, prod_000152, prod_000156
- clip_0.5: prod_000264, prod_000533, prod_000156, prod_000537, prod_000274

![Query prod_000150](./error_cases/error_case_01_needs_review.png)

### Trường hợp #2 — query `prod_000516`

**Nhãn gợi ý: NEEDS_REVIEW**

- Số relevant theo ground truth: 7 item
- AP@10 - EfficientNet-B0: 0.018, ResNet: 0.029, SBERT: 0.143, CLIP(0.5): 0.071
- Nhãn gợi ý: NEEDS_REVIEW. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: Chưa đạt điều kiện chẩn đoán rõ cho nhánh ảnh, văn bản, alpha hoặc ground truth; cần xem kết quả và nhãn thủ công.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.2; mức tăng so với 0.5: +0.029.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=shirt, color=maroon, material=leather, style=casual

ID trong top-5 để đối chiếu:

- effnet: prod_000389, prod_000437, prod_000688, prod_000396, prod_000672
- resnet: prod_000396, prod_000675, prod_000688, prod_000437, prod_000434
- sbert: prod_000434, prod_000391, prod_000435, prod_000431, prod_000691
- clip_0.5: prod_000670, prod_000434, prod_000673, prod_000686, prod_000666

![Query prod_000516](./error_cases/error_case_02_needs_review.png)

### Trường hợp #3 — query `prod_000326`

**Nhãn gợi ý: NEEDS_REVIEW**

- Số relevant theo ground truth: 91 item
- AP@10 - EfficientNet-B0: 0.042, ResNet: 0.039, SBERT: 0.100, CLIP(0.5): 0.150
- Nhãn gợi ý: NEEDS_REVIEW. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: Chưa đạt điều kiện chẩn đoán rõ cho nhánh ảnh, văn bản, alpha hoặc ground truth; cần xem kết quả và nhãn thủ công.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.5; mức tăng so với 0.5: +0.000.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=shirt, color=gray, material=polyester, style=casual

ID trong top-5 để đối chiếu:

- effnet: prod_000468, prod_000375, prod_000483, prod_000406, prod_000792
- resnet: prod_000375, prod_000302, prod_000468, prod_000779, prod_000487
- sbert: prod_000343, prod_000377, prod_000384, prod_000385, prod_000369
- clip_0.5: prod_000336, prod_000468, prod_000375, prod_000343, prod_000369

![Query prod_000326](./error_cases/error_case_03_needs_review.png)

### Trường hợp #4 — query `prod_000635`

**Nhãn gợi ý: NEEDS_REVIEW**

- Số relevant theo ground truth: 27 item
- AP@10 - EfficientNet-B0: 0.037, ResNet: 0.067, SBERT: 0.282, CLIP(0.5): 0.035
- Nhãn gợi ý: NEEDS_REVIEW. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: Chưa đạt điều kiện chẩn đoán rõ cho nhánh ảnh, văn bản, alpha hoặc ground truth; cần xem kết quả và nhãn thủ công.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.2; mức tăng so với 0.5: +0.000.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=shoes, color=blue, material=suede, style=casual

ID trong top-5 để đối chiếu:

- effnet: prod_000646, prod_000641, prod_000625, prod_000642, prod_000630
- resnet: prod_000641, prod_000646, prod_000625, prod_000630, prod_000642
- sbert: prod_000137, prod_000157, prod_000629, prod_000646, prod_000634
- clip_0.5: prod_000646, prod_000630, prod_000625, prod_000641, prod_000629

![Query prod_000635](./error_cases/error_case_04_needs_review.png)

### Trường hợp #5 — query `prod_000754`

**Nhãn gợi ý: NEEDS_REVIEW**

- Số relevant theo ground truth: 63 item
- AP@10 - EfficientNet-B0: 0.050, ResNet: 0.170, SBERT: 0.102, CLIP(0.5): 0.129
- Nhãn gợi ý: NEEDS_REVIEW. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: Chưa đạt điều kiện chẩn đoán rõ cho nhánh ảnh, văn bản, alpha hoặc ground truth; cần xem kết quả và nhãn thủ công.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.2; mức tăng so với 0.5: +0.011.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=shirt, color=teal, material=denim, style=casual

ID trong top-5 để đối chiếu:

- effnet: prod_000046, prod_000753, prod_000763, prod_000742, prod_000421
- resnet: prod_000753, prod_000763, prod_000421, prod_000423, prod_000700
- sbert: prod_000724, prod_000720, prod_000722, prod_000726, prod_000714
- clip_0.5: prod_000751, prod_000707, prod_000742, prod_000706, prod_000756

![Query prod_000754](./error_cases/error_case_05_needs_review.png)

### Trường hợp #6 — query `prod_000723`

**Nhãn gợi ý: NEEDS_REVIEW**

- Số relevant theo ground truth: 76 item
- AP@10 - EfficientNet-B0: 0.056, ResNet: 0.010, SBERT: 0.300, CLIP(0.5): 0.100
- Nhãn gợi ý: NEEDS_REVIEW. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: Chưa đạt điều kiện chẩn đoán rõ cho nhánh ảnh, văn bản, alpha hoặc ground truth; cần xem kết quả và nhãn thủ công.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.8; mức tăng so với 0.5: +0.083.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=shirt, color=brown, material=polyester, style=casual

ID trong top-5 để đối chiếu:

- effnet: prod_000724, prod_000747, prod_000422, prod_000407, prod_000481
- resnet: prod_000407, prod_000747, prod_000724, prod_000481, prod_000476
- sbert: prod_000760, prod_000395, prod_000765, prod_000040, prod_000721
- clip_0.5: prod_000407, prod_000422, prod_000724, prod_000697, prod_000729

![Query prod_000723](./error_cases/error_case_06_needs_review.png)

### Trường hợp #7 — query `prod_000653`

**Nhãn gợi ý: IMAGE_EMBEDDING_FAILURE**

- Số relevant theo ground truth: 25 item
- AP@10 - EfficientNet-B0: 0.037, ResNet: 0.097, SBERT: 0.380, CLIP(0.5): 0.013
- Nhãn gợi ý: IMAGE_EMBEDDING_FAILURE. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: AP SBERT=0.380, ResNet=0.097; chênh lệch >0.2 và ResNet<0.15. Đây là dấu hiệu cần kiểm tra nhánh ảnh theo bộ nhãn hiện tại.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.8; mức tăng so với 0.5: +0.127.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=shoes, color=navy, material=rubber, style=casual

ID trong top-5 để đối chiếu:

- effnet: prod_000630, prod_000637, prod_000649, prod_000635, prod_000628
- resnet: prod_000637, prod_000621, prod_000647, prod_000624, prod_000651
- sbert: prod_000264, prod_000531, prod_000529, prod_000639, prod_000273
- clip_0.5: prod_000637, prod_000636, prod_000639, prod_000651, prod_000649

![Query prod_000653](./error_cases/error_case_07_image_embedding_failure.png)

### Trường hợp #8 — query `prod_000286`

**Nhãn gợi ý: NEEDS_REVIEW**

- Số relevant theo ground truth: 14 item
- AP@10 - EfficientNet-B0: 0.200, ResNet: 0.120, SBERT: 0.100, CLIP(0.5): 0.129
- Nhãn gợi ý: NEEDS_REVIEW. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: Chưa đạt điều kiện chẩn đoán rõ cho nhánh ảnh, văn bản, alpha hoặc ground truth; cần xem kết quả và nhãn thủ công.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.2; mức tăng so với 0.5: +0.054.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=bag, color=white, material=nylon, style=casual

ID trong top-5 để đối chiếu:

- effnet: prod_000617, prod_000193, prod_000175, prod_000203, prod_000198
- resnet: prod_000193, prod_000212, prod_000177, prod_000214, prod_000617
- sbert: prod_000177, prod_000175, prod_000198, prod_000212, prod_000193
- clip_0.5: prod_000175, prod_000198, prod_000214, prod_000177, prod_000619

![Query prod_000286](./error_cases/error_case_08_needs_review.png)

### Trường hợp #9 — query `prod_000259`

**Nhãn gợi ý: NEEDS_REVIEW**

- Số relevant theo ground truth: 43 item
- AP@10 - EfficientNet-B0: 0.149, ResNet: 0.096, SBERT: 0.261, CLIP(0.5): 0.075
- Nhãn gợi ý: NEEDS_REVIEW. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: Chưa đạt điều kiện chẩn đoán rõ cho nhánh ảnh, văn bản, alpha hoặc ground truth; cần xem kết quả và nhãn thủ công.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.8; mức tăng so với 0.5: +0.077.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=shoes, color=brown, material=suede, style=casual

ID trong top-5 để đối chiếu:

- effnet: prod_000249, prod_000519, prod_000257, prod_000522, prod_000080
- resnet: prod_000252, prod_000272, prod_000522, prod_000261, prod_000249
- sbert: prod_000260, prod_000240, prod_000267, prod_000266, prod_000258
- clip_0.5: prod_000249, prod_000241, prod_000258, prod_000240, prod_000257

![Query prod_000259](./error_cases/error_case_09_needs_review.png)

### Trường hợp #10 — query `prod_000018`

**Nhãn gợi ý: IMAGE_EMBEDDING_FAILURE**

- Số relevant theo ground truth: 8 item
- AP@10 - EfficientNet-B0: 0.000, ResNet: 0.000, SBERT: 0.551, CLIP(0.5): 0.039
- Nhãn gợi ý: IMAGE_EMBEDDING_FAILURE. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: AP SBERT=0.551, ResNet=0.000; chênh lệch >0.2 và ResNet<0.15. Đây là dấu hiệu cần kiểm tra nhánh ảnh theo bộ nhãn hiện tại.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.2; mức tăng so với 0.5: +0.048.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=shirt, color=blue, material=satin, style=sporty

ID trong top-5 để đối chiếu:

- effnet: prod_000364, prod_000658, prod_000063, prod_000386, prod_000468
- resnet: prod_000778, prod_000474, prod_000030, prod_000658, prod_000705
- sbert: prod_000658, prod_000006, prod_000631, prod_000644, prod_000023
- clip_0.5: prod_000658, prod_000030, prod_000054, prod_000035, prod_000026

![Query prod_000018](./error_cases/error_case_10_image_embedding_failure.png)

### Trường hợp #11 — query `prod_000086`

**Nhãn gợi ý: NEEDS_REVIEW**

- Số relevant theo ground truth: 10 item
- AP@10 - EfficientNet-B0: 0.122, ResNet: 0.125, SBERT: 0.237, CLIP(0.5): 0.129
- Nhãn gợi ý: NEEDS_REVIEW. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: Chưa đạt điều kiện chẩn đoán rõ cho nhánh ảnh, văn bản, alpha hoặc ground truth; cần xem kết quả và nhãn thủ công.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.2; mức tăng so với 0.5: +0.024.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=shoes, color=blue, material=suede, style=sporty

ID trong top-5 để đối chiếu:

- effnet: prod_000085, prod_000100, prod_000106, prod_000087, prod_000104
- resnet: prod_000085, prod_000161, prod_000106, prod_000098, prod_000624
- sbert: prod_000085, prod_000082, prod_000098, prod_000079, prod_000106
- clip_0.5: prod_000085, prod_000100, prod_000099, prod_000087, prod_000084

![Query prod_000086](./error_cases/error_case_11_needs_review.png)

### Trường hợp #12 — query `prod_000692`

**Nhãn gợi ý: IMAGE_EMBEDDING_FAILURE**

- Số relevant theo ground truth: 25 item
- AP@10 - EfficientNet-B0: 0.000, ResNet: 0.017, SBERT: 0.600, CLIP(0.5): 0.000
- Nhãn gợi ý: IMAGE_EMBEDDING_FAILURE. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: AP SBERT=0.600, ResNet=0.017; chênh lệch >0.2 và ResNet<0.15. Đây là dấu hiệu cần kiểm tra nhánh ảnh theo bộ nhãn hiện tại.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.2; mức tăng so với 0.5: +0.000.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=shirt, color=green, material=satin, style=casual

ID trong top-5 để đối chiếu:

- effnet: prod_000331, prod_000433, prod_000693, prod_000668, prod_000396
- resnet: prod_000676, prod_000390, prod_000331, prod_000670, prod_000400
- sbert: prod_000682, prod_000393, prod_000515, prod_000225, prod_000381
- clip_0.5: prod_000676, prod_000688, prod_000396, prod_000667, prod_000674

![Query prod_000692](./error_cases/error_case_12_image_embedding_failure.png)

### Trường hợp #13 — query `prod_000636`

**Nhãn gợi ý: NEEDS_REVIEW**

- Số relevant theo ground truth: 20 item
- AP@10 - EfficientNet-B0: 0.120, ResNet: 0.166, SBERT: 0.011, CLIP(0.5): 0.327
- Nhãn gợi ý: NEEDS_REVIEW. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: Chưa đạt điều kiện chẩn đoán rõ cho nhánh ảnh, văn bản, alpha hoặc ground truth; cần xem kết quả và nhãn thủ công.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.8; mức tăng so với 0.5: +0.086.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=shoes, color=pink, material=canvas, style=casual

ID trong top-5 để đối chiếu:

- effnet: prod_000639, prod_000651, prod_000637, prod_000624, prod_000638
- resnet: prod_000637, prod_000651, prod_000624, prod_000639, prod_000652
- sbert: prod_000637, prod_000624, prod_000518, prod_000160, prod_000161
- clip_0.5: prod_000651, prod_000639, prod_000649, prod_000637, prod_000638

![Query prod_000636](./error_cases/error_case_13_needs_review.png)

### Trường hợp #14 — query `prod_000274`

**Nhãn gợi ý: NEEDS_REVIEW**

- Số relevant theo ground truth: 25 item
- AP@10 - EfficientNet-B0: 0.050, ResNet: 0.167, SBERT: 0.100, CLIP(0.5): 0.308
- Nhãn gợi ý: NEEDS_REVIEW. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: Chưa đạt điều kiện chẩn đoán rõ cho nhánh ảnh, văn bản, alpha hoặc ground truth; cần xem kết quả và nhãn thủ công.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.3; mức tăng so với 0.5: +0.000.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=shoes, color=gray, material=rubber, style=casual

ID trong top-5 để đối chiếu:

- effnet: prod_000236, prod_000273, prod_000135, prod_000123, prod_000250
- resnet: prod_000273, prod_000236, prod_000264, prod_000254, prod_000123
- sbert: prod_000150, prod_000263, prod_000108, prod_000139, prod_000532
- clip_0.5: prod_000273, prod_000236, prod_000264, prod_000536, prod_000154

![Query prod_000274](./error_cases/error_case_14_needs_review.png)

### Trường hợp #15 — query `prod_000362`

**Nhãn gợi ý: IMAGE_EMBEDDING_FAILURE**

- Số relevant theo ground truth: 32 item
- AP@10 - EfficientNet-B0: 0.037, ResNet: 0.042, SBERT: 0.500, CLIP(0.5): 0.083
- Nhãn gợi ý: IMAGE_EMBEDDING_FAILURE. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: AP SBERT=0.500, ResNet=0.042; chênh lệch >0.2 và ResNet<0.15. Đây là dấu hiệu cần kiểm tra nhánh ảnh theo bộ nhãn hiện tại.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.8; mức tăng so với 0.5: +0.377.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=shirt, color=purple, material=silk, style=casual

ID trong top-5 để đối chiếu:

- effnet: prod_000365, prod_000781, prod_000785, prod_000782, prod_000800
- resnet: prod_000451, prod_000782, prod_000781, prod_000463, prod_000797
- sbert: prod_000364, prod_000798, prod_000779, prod_000581, prod_000564
- clip_0.5: prod_000785, prod_000782, prod_000787, prod_000781, prod_000365

![Query prod_000362](./error_cases/error_case_15_image_embedding_failure.png)

### Trường hợp #16 — query `prod_000342`

**Nhãn gợi ý: NEEDS_REVIEW**

- Số relevant theo ground truth: 17 item
- AP@10 - EfficientNet-B0: 0.171, ResNet: 0.126, SBERT: 0.304, CLIP(0.5): 0.111
- Nhãn gợi ý: NEEDS_REVIEW. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: Chưa đạt điều kiện chẩn đoán rõ cho nhánh ảnh, văn bản, alpha hoặc ground truth; cần xem kết quả và nhãn thủ công.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.8; mức tăng so với 0.5: +0.082.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=shirt, color=blue, material=cotton, style=formal

ID trong top-5 để đối chiếu:

- effnet: prod_000318, prod_000162, prod_000163, prod_000168, prod_000166
- resnet: prod_000368, prod_000417, prod_000514, prod_000318, prod_000682
- sbert: prod_000318, prod_000378, prod_000319, prod_000331, prod_000167
- clip_0.5: prod_000162, prod_000163, prod_000318, prod_000166, prod_000167

![Query prod_000342](./error_cases/error_case_16_needs_review.png)

### Trường hợp #17 — query `prod_000628`

**Nhãn gợi ý: TEXT_METADATA_FAILURE**

- Số relevant theo ground truth: 25 item
- AP@10 - EfficientNet-B0: 0.073, ResNet: 0.327, SBERT: 0.034, CLIP(0.5): 0.307
- Nhãn gợi ý: TEXT_METADATA_FAILURE. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: AP ResNet=0.327, SBERT=0.034; chênh lệch >0.2 và SBERT<0.15. Đây là dấu hiệu cần kiểm tra nhánh văn bản, chưa xác nhận metadata sai.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.7; mức tăng so với 0.5: +0.048.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=shoes, color=pink, material=suede, style=casual

ID trong top-5 để đối chiếu:

- effnet: prod_000630, prod_000240, prod_000649, prod_000625, prod_000238
- resnet: prod_000649, prod_000640, prod_000240, prod_000106, prod_000636
- sbert: prod_000103, prod_000076, prod_000151, prod_000261, prod_000271
- clip_0.5: prod_000649, prod_000638, prod_000630, prod_000648, prod_000637

![Query prod_000628](./error_cases/error_case_17_text_metadata_failure.png)

### Trường hợp #18 — query `prod_000144`

**Nhãn gợi ý: IMAGE_EMBEDDING_FAILURE**

- Số relevant theo ground truth: 10 item
- AP@10 - EfficientNet-B0: 0.088, ResNet: 0.092, SBERT: 0.463, CLIP(0.5): 0.115
- Nhãn gợi ý: IMAGE_EMBEDDING_FAILURE. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: AP SBERT=0.463, ResNet=0.092; chênh lệch >0.2 và ResNet<0.15. Đây là dấu hiệu cần kiểm tra nhánh ảnh theo bộ nhãn hiện tại.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.8; mức tăng so với 0.5: +0.069.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=shoes, color=red, material=denim, style=casual

ID trong top-5 để đối chiếu:

- effnet: prod_000158, prod_000643, prod_000157, prod_000625, prod_000137
- resnet: prod_000158, prod_000157, prod_000625, prod_000137, prod_000643
- sbert: prod_000642, prod_000641, prod_000630, prod_000625, prod_000158
- clip_0.5: prod_000157, prod_000158, prod_000629, prod_000642, prod_000641

![Query prod_000144](./error_cases/error_case_18_image_embedding_failure.png)

### Trường hợp #19 — query `prod_000023`

**Nhãn gợi ý: IMAGE_EMBEDDING_FAILURE**

- Số relevant theo ground truth: 26 item
- AP@10 - EfficientNet-B0: 0.033, ResNet: 0.116, SBERT: 0.586, CLIP(0.5): 0.025
- Nhãn gợi ý: IMAGE_EMBEDDING_FAILURE. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: AP SBERT=0.586, ResNet=0.116; chênh lệch >0.2 và ResNet<0.15. Đây là dấu hiệu cần kiểm tra nhánh ảnh theo bộ nhãn hiện tại.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.2; mức tăng so với 0.5: +0.028.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=shirt, color=blue, material=linen, style=sporty

ID trong top-5 để đối chiếu:

- effnet: prod_000011, prod_000041, prod_000505, prod_000039, prod_000568
- resnet: prod_000041, prod_000505, prod_000011, prod_000033, prod_000009
- sbert: prod_000644, prod_000631, prod_000505, prod_000006, prod_000053
- clip_0.5: prod_000039, prod_000725, prod_000011, prod_000006, prod_000041

![Query prod_000023](./error_cases/error_case_19_image_embedding_failure.png)

### Trường hợp #20 — query `prod_000695`

**Nhãn gợi ý: IMAGE_EMBEDDING_FAILURE**

- Số relevant theo ground truth: 33 item
- AP@10 - EfficientNet-B0: 0.112, ResNet: 0.062, SBERT: 0.600, CLIP(0.5): 0.033
- Nhãn gợi ý: IMAGE_EMBEDDING_FAILURE. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: AP SBERT=0.600, ResNet=0.062; chênh lệch >0.2 và ResNet<0.15. Đây là dấu hiệu cần kiểm tra nhánh ảnh theo bộ nhãn hiện tại.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.8; mức tăng so với 0.5: +0.107.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=shirt, color=navy, material=nylon, style=casual

ID trong top-5 để đối chiếu:

- effnet: prod_000694, prod_000675, prod_000686, prod_000676, prod_000677
- resnet: prod_000691, prod_000667, prod_000675, prod_000437, prod_000694
- sbert: prod_000672, prod_000671, prod_000675, prod_000446, prod_000050
- clip_0.5: prod_000668, prod_000696, prod_000675, prod_000694, prod_000690

![Query prod_000695](./error_cases/error_case_20_image_embedding_failure.png)

### Trường hợp #21 — query `prod_000162`

**Nhãn gợi ý: IMAGE_EMBEDDING_FAILURE**

- Số relevant theo ground truth: 116 item
- AP@10 - EfficientNet-B0: 0.058, ResNet: 0.140, SBERT: 0.600, CLIP(0.5): 0.020
- Nhãn gợi ý: IMAGE_EMBEDDING_FAILURE. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: AP SBERT=0.600, ResNet=0.140; chênh lệch >0.2 và ResNet<0.15. Đây là dấu hiệu cần kiểm tra nhánh ảnh theo bộ nhãn hiện tại.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.2; mức tăng so với 0.5: +0.013.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=shirt, color=white, material=polyester, style=casual

ID trong top-5 để đối chiếu:

- effnet: prod_000318, prod_000682, prod_000342, prod_000168, prod_000429
- resnet: prod_000430, prod_000168, prod_000682, prod_000683, prod_000435
- sbert: prod_000168, prod_000665, prod_000316, prod_000674, prod_000679
- clip_0.5: prod_000318, prod_000342, prod_000166, prod_000167, prod_000388

![Query prod_000162](./error_cases/error_case_21_image_embedding_failure.png)

### Trường hợp #22 — query `prod_000397`

**Nhãn gợi ý: IMAGE_EMBEDDING_FAILURE**

- Số relevant theo ground truth: 87 item
- AP@10 - EfficientNet-B0: 0.123, ResNet: 0.121, SBERT: 0.529, CLIP(0.5): 0.080
- Nhãn gợi ý: IMAGE_EMBEDDING_FAILURE. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: AP SBERT=0.529, ResNet=0.121; chênh lệch >0.2 và ResNet<0.15. Đây là dấu hiệu cần kiểm tra nhánh ảnh theo bộ nhãn hiện tại.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.8; mức tăng so với 0.5: +0.093.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=shirt, color=purple, material=denim, style=casual

ID trong top-5 để đối chiếu:

- effnet: prod_000433, prod_000440, prod_000387, prod_000515, prod_000672
- resnet: prod_000390, prod_000381, prod_000429, prod_000330, prod_000389
- sbert: prod_000440, prod_000689, prod_000330, prod_000788, prod_000434
- clip_0.5: prod_000691, prod_000438, prod_000665, prod_000440, prod_000389

![Query prod_000397](./error_cases/error_case_22_image_embedding_failure.png)

### Trường hợp #23 — query `prod_000529`

**Nhãn gợi ý: NEEDS_REVIEW**

- Số relevant theo ground truth: 25 item
- AP@10 - EfficientNet-B0: 0.000, ResNet: 0.167, SBERT: 0.422, CLIP(0.5): 0.290
- Nhãn gợi ý: NEEDS_REVIEW. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: Chưa đạt điều kiện chẩn đoán rõ cho nhánh ảnh, văn bản, alpha hoặc ground truth; cần xem kết quả và nhãn thủ công.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.3; mức tăng so với 0.5: +0.014.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=shoes, color=navy, material=rubber, style=casual

ID trong top-5 để đối chiếu:

- effnet: prod_000236, prod_000123, prod_000126, prod_000135, prod_000130
- resnet: prod_000536, prod_000532, prod_000531, prod_000154, prod_000537
- sbert: prod_000531, prod_000264, prod_000653, prod_000532, prod_000530
- clip_0.5: prod_000531, prod_000264, prod_000530, prod_000236, prod_000534

![Query prod_000529](./error_cases/error_case_23_needs_review.png)

### Trường hợp #24 — query `prod_000766`

**Nhãn gợi ý: IMAGE_EMBEDDING_FAILURE**

- Số relevant theo ground truth: 8 item
- AP@10 - EfficientNet-B0: 0.014, ResNet: 0.000, SBERT: 0.875, CLIP(0.5): 0.000
- Nhãn gợi ý: IMAGE_EMBEDDING_FAILURE. Phân loại tự động cần được kiểm tra thủ công.
- Lý do: AP SBERT=0.875, ResNet=0.000; chênh lệch >0.2 và ResNet<0.15. Đây là dấu hiệu cần kiểm tra nhánh ảnh theo bộ nhãn hiện tại.
- Alpha có AP cao nhất trong các giá trị đã thử: 0.2; mức tăng so với 0.5: +0.000.
- Material là giá trị trong metadata; kết quả này không xác minh chất liệu thật của sản phẩm.
- Query thuộc tính: cat=watch, color=silver, material=satin, style=casual

ID trong top-5 để đối chiếu:

- effnet: prod_000773, prod_000172, prod_000358, prod_000352, prod_000209
- resnet: prod_000773, prod_000512, prod_000353, prod_000349, prod_000282
- sbert: prod_000115, prod_000114, prod_000120, prod_000278, prod_000283
- clip_0.5: prod_000512, prod_000358, prod_000159, prod_000353, prod_000773

![Query prod_000766](./error_cases/error_case_24_image_embedding_failure.png)

## 5. Bước kiểm tra tiếp theo

- Đối chiếu ảnh và ID của từng query với lý do được ghi ở trên.
- Với GROUND_TRUTH_FLAW, kiểm tra phiên bản metadata và quy tắc trong ground_truth.pkl; với NEEDS_REVIEW, bổ sung nhận xét thủ công trước khi kết luận nguyên nhân.
- Khi so sánh các mô hình, ghi rõ kết quả gồm cả quy tắc xếp hạng và tiêu chí tạo nhãn. Nhãn dựa trên thuộc tính không đánh giá đầy đủ độ giống nhau về hình dáng.
- Chọn alpha chung trên tập kiểm định riêng; thử nhiều alpha trên các ca lỗi chỉ giúp phân tích độ nhạy.

Các ảnh của lần chạy trước được giữ trong reports/error_cases_archive/ để tránh nhầm với ảnh hiện tại.
