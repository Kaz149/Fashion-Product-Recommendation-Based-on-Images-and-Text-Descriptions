# Chạy đánh giá trên Windows

Mở PowerShell ở thư mục chứa `app.py`, trong môi trường Python 3.11 đã cài các thư viện và trọng số mô hình của dự án.

Để **tính lại** các chỉ số và lưu sang thư mục riêng:

```powershell
py -3.11 scripts/06_evaluate_all.py --outdir reports/kiem_tra
```

Mỗi dòng ứng với một cấu hình. Hai lần chạy CLIP Multimodal khác nhau ở hệ số alpha: alpha là trọng số của văn bản; ảnh nhận trọng số còn lại. Thêm `--verbose` nếu cần xem thông báo chuẩn hóa từ khóa và bảng chỉ số chi tiết. Nếu một cấu hình bị lỗi, script dừng; hãy đọc tên cấu hình và thông báo lỗi trước khi chạy lại.

Để **chỉ đọc kết quả đã lưu** trong `reports/metrics.csv`:

```powershell
py -3.11 scripts/06_evaluate_all.py --show-saved
```

Đọc kết quả lần chạy riêng bằng cách thêm `--outdir reports/kiem_tra` vào lệnh trên. Tab đánh giá trên giao diện đọc từ `reports/`. Chạy script không có `--outdir` nếu muốn thay bảng và biểu đồ ở tab đó.

Trong bộ dữ liệu đi kèm, có 115 truy vấn. Một truy vấn không có sản phẩm nào thỏa quy tắc đối chiếu nên script 06 tính trung bình trên 114 truy vấn. Quy tắc của lần chạy này là cùng nhóm sản phẩm và khớp ít nhất hai trong ba thuộc tính: màu, chất liệu, phong cách. Nhãn chất liệu lấy từ dữ liệu, chưa được xác minh cho từng món.

- **Recall@10**: với từng truy vấn hợp lệ, lấy số sản phẩm phù hợp tìm được trong 10 vị trí đầu chia cho tổng số sản phẩm phù hợp; sau đó lấy trung bình.
- **mAP@10**: với từng truy vấn, tính độ chính xác tại từng vị trí có sản phẩm phù hợp trong 10 vị trí đầu, cộng lại và chia cho số nhỏ hơn giữa 10 và tổng số sản phẩm phù hợp. Lấy trung bình trên các truy vấn hợp lệ. Vì vậy, một sản phẩm phù hợp xuất hiện sớm có giá trị hơn khi nó xuất hiện muộn.

Mở giao diện bằng `py -3.11 -m streamlit run app.py`. Không cần chạy Rebuild chỉ để xem số liệu đã có.
