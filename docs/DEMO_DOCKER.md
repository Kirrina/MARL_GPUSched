# Chạy GPU Scheduling Demo bằng Docker

## Mình chọn kiểu nào?

Đây là **web app**: Streamlit chạy trong container và mở giao diện bằng trình duyệt. Chạy trên máy cá nhân thì địa chỉ là `http://localhost:8501`; nếu triển khai container lên máy chủ thì người xem mở URL của máy chủ.

Docker không tạo file cài đặt `.exe`. Hướng desktop app sẽ cần một bộ đóng gói riêng, nên chưa dùng cho phiên bản này.

## Chuẩn bị model

Checkpoint và config không được chép vào Docker image. Đặt một thư mục kết quả đã chọn vào `demo_assets/results/`, giữ nguyên cấu trúc `config_snapshot.json` cùng thư mục seed chứa `best.pt`. Ví dụ:

```text
demo_assets/results/policy_1/
├── config_snapshot.json
└── seed_0/
    └── best.pt
```

App sẽ tìm các `best.pt` bên trong thư mục này và hiện thành `Policy 1`, `Policy 2`, ... Nếu muốn hiện thêm policy, đặt thêm thư mục kết quả tương ứng vào đây. Không chép toàn bộ thư mục `results/` nghiên cứu vào đây vì app sẽ liệt kê mọi checkpoint tìm thấy.

## Chạy trên Windows

1. Cài Docker Desktop và mở Docker Desktop.
2. Mở PowerShell ở thư mục gốc dự án.
3. Chạy:

   ```powershell
   docker compose up --build
   ```

4. Mở `http://localhost:8501` trong trình duyệt.
5. Dừng app bằng `Ctrl+C`; để chạy nền, dùng `docker compose up -d`. Dừng nền bằng `docker compose down`.

Muốn dùng Philly, đặt các file `philly_load_040.json`, `philly_load_065.json` và `philly_load_085.json` trong `workloads/philly/t6_2/test_profiles/`. Compose mount thư mục này vào container; nếu trace không có, app tự ẩn lựa chọn Philly. Bạn cũng có thể chọn Synthetic hoặc tải workload của bạn lên trong app.

## Triển khai lên web

Đưa image lên một máy chủ chạy Docker, mở cổng `8501` hoặc đặt reverse proxy HTTPS ở phía trước. Cấp checkpoint cho container qua thư mục mount tại `/app/demo_assets/results`. Không đưa checkpoint hoặc trace lớn vào Git/Docker image.
