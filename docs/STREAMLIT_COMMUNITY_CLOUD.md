# GPU Scheduling Demo

Ứng dụng demo đã được deploy trên Streamlit Community Cloud:
[Mở ứng dụng GPU Scheduling Demo](https://marlgpusched-aqrbdztuxrscklqgeedht9.streamlit.app/)

Demo chạy policy MARL đã huấn luyện và các baseline trên cùng một workload, để so sánh trực tiếp từng bước lập lịch. Đây là mô phỏng, không phải scheduler chạy thật.

## Demo làm được gì

- Chọn workload: Synthetic hoặc Philly (chọn khoảng thời gian).
- Chọn phương pháp: policy MARL (checkpoint `best.pt` đã chọn) hoặc baseline.
- Điều khiển mô phỏng bằng Step, Play, Reset.
- Mỗi phương pháp có simulator riêng nhưng dùng cùng workload, nên kết quả so sánh công bằng.
- Tải kết quả về dạng CSV.

## Cách app được lắp ráp

| Thành phần | Nằm ở đâu | Ghi chú |
| --- | --- | --- |
| Mã nguồn, config, `requirements.txt` | GitHub | Streamlit Community Cloud lấy app từ repository, entry point là `app.py` ở root. |
| Checkpoint và `config_snapshot.json` | GitHub, trong `results/` | Chỉ giữ policy dùng cho demo. App quét `results/` để tìm checkpoint. |
| Workload Philly lớn | Cloudflare R2 (bucket private) | App tải bằng `boto3`, cache bằng `st.cache_data`. |
| Workload Philly nhỏ | `workload/philly/` trong repo | Dùng được ngay, không cần R2. |
| R2 credentials | Streamlit Secrets, mục `[r2]` | Token chỉ đọc (Object Read), giới hạn vào đúng bucket. Không nằm trong Git. |

Ràng buộc cần nhớ:

- Checkpoint và snapshot phải cùng thư mục policy: `results/policy_N/checkpoints/best.pt` và `results/policy_N/config_snapshot.json`. App tìm snapshot ở thư mục cha của thư mục chứa `best.pt`.
- Snapshot phải khớp checkpoint, nếu không app không nạp được model.
- App ép model sang CPU để chạy trên Community Cloud.
- `.gitignore` bỏ qua cả `results/`. Muốn đưa checkpoint lên Git phải whitelist hoặc `git add -f` đúng các file cần, không add cả thư mục.

## Vận hành

### Cập nhật app

Push commit lên branch đã chọn, Community Cloud tự redeploy. Sau khi sửa Secrets, mở app và kiểm tra lại.

### Đổi policy hoặc thêm seed

1. Chọn `best.pt` mới (xem [MANUAL](MANUAL.md) để biết nơi lưu).
2. Đặt `best.pt` và `config_snapshot.json` vào `results/policy_N/` theo đúng cấu trúc trên.
3. Whitelist hoặc force-add đúng hai file đó, rồi push.

Chạy lại train (mục 0 của manual xóa `results/`) sẽ làm mất checkpoint đang dùng cho demo. Hãy sao lưu trước, hoặc giữ bản policy demo ở nơi khác.

### Thêm workload Philly

1. Upload JSON đã preprocess (có `header`, `jobs`, `content_hash`) lên R2, ví dụ `philly/t6_2/test_profiles/philly_load_040.json`. Không upload raw trace.
2. Object key phải bắt đầu bằng `philly/...` để loader tìm thấy. `load_workload()` kiểm tra định dạng và hash sau khi tải.

### Đổi hoặc thu hồi key R2

1. Tạo token đọc mới trong Cloudflare, giới hạn vào bucket workload.
2. Cập nhật Secrets trên Streamlit (App settings → Secrets).
3. Thu hồi token cũ trong Cloudflare.

Làm ngay các bước này nếu nghi ngờ key bị lộ. Secrets trên Streamlit Cloud không tự đồng bộ về máy; chạy local cần `.streamlit/secrets.toml` riêng, và file này không được commit.

Mẫu Secrets:

```toml
[r2]
account_id = "CLOUDFLARE_ACCOUNT_ID"
endpoint_url = "https://CLOUDFLARE_ACCOUNT_ID.r2.cloudflarestorage.com"
bucket = "gpu-scheduling-workloads"
access_key_id = "R2_READ_ONLY_ACCESS_KEY_ID"
secret_access_key = "R2_READ_ONLY_SECRET_ACCESS_KEY"
```

Không dán dấu ``` vào ô Secrets.

## Xử lý sự cố

| Triệu chứng | Nguyên nhân thường gặp | Cách xử lý |
| --- | --- | --- |
| Build lỗi khi cài package | `requirements.txt` | Đọc log build bên phải, sửa dependency |
| Lỗi import | Cấu trúc package | Kiểm tra log và đường dẫn import |
| Không nạp được MARL | Checkpoint và snapshot không khớp hoặc sai thư mục | Kiểm tra cấu trúc `results/policy_N/` |
| `AccessDenied` khi tải Philly | Token sai scope hoặc thiếu Object Read | Tạo lại token đúng bucket |
| Không tìm thấy object | Sai tên bucket hoặc object key | So từng ký tự với dashboard R2 |
| Philly tải lại liên tục | Cache không hoạt động | Kiểm tra `st.cache_data` và tham số hàm tải |

## Giới hạn

- Là mô phỏng trên workload có sẵn; chưa kiểm chứng trên cluster thực.
- Policy cố định, không tự học khi chạy demo (xem Hướng phát triển trong README).
- Repo public thì mã nguồn và checkpoint trong repo cũng công khai.

## Tài liệu chính thức

- [Deploy app trên Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
- [Secrets cho Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)
- [Cloudflare R2: API S3-compatible](https://developers.cloudflare.com/r2/get-started/s3/)
- [Cloudflare R2: API tokens](https://developers.cloudflare.com/r2/api/tokens/)
