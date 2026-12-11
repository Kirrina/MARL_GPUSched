# Hướng dẫn triển khai GPU Scheduling Demo

Tài liệu này là checklist để deploy sau khi đã có checkpoint MARL được chọn. App chạy trên Streamlit Community Cloud; checkpoint nhỏ có thể để trong GitHub, còn trace Philly để trong Cloudflare R2. Không cần Docker cho phương án này.

## Kiến trúc sau khi deploy

| Thành phần | Đặt ở đâu | Lý do |
| --- | --- | --- |
| Mã nguồn, config, `requirements.txt` | GitHub | Streamlit Community Cloud lấy app từ repository. |
| Một checkpoint đã chọn và `config_snapshot.json` tương ứng | GitHub trong `results/` | App hiện quét `results/` để tìm checkpoint. Checkpoint hiện tại nhỏ; không cần đưa toàn bộ training runs lên repo. |
| Trace Philly lớn | Cloudflare R2 | Giữ dữ liệu ngoài GitHub; app tải trace khi cần. |
| R2 credentials | Streamlit app Secrets | Không đưa key vào code hoặc GitHub. |
| Simulator và workload đang chạy | Bộ nhớ của app khi đang dùng | Mỗi phương pháp vẫn tạo simulator riêng với cùng workload. |

## Trạng thái hiện tại và việc cần làm

| Hạng mục | Trạng thái trong repo | Việc cần làm trước khi dùng |
| --- | --- | --- |
| Streamlit app | Có | Mở/chạy thử local và sửa lỗi còn lại trước khi push. |
| CPU-only dependencies | Có `requirements.txt` | Deploy thử; nếu Community Cloud báo lỗi dependency thì xử lý theo log build. |
| Nạp checkpoint | Có | Chọn một policy, giữ nguyên cấu trúc thư mục cùng `config_snapshot.json`. |
| Chọn Philly từ repo | Có, đọc workload trong `workload/philly/` | Các workload trong thư mục này dùng được local mà không cần R2. |
| Cloudflare R2 | Loader dùng `boto3` đã có trong app; `requirements.txt` đã có SDK | Tạo bucket, upload workload, rồi cấu hình `[r2]` trong Secrets. Máy local và Streamlit Cloud cần cấu hình Secrets riêng. |
| Deploy Community Cloud | Chưa deploy | Chỉ làm sau khi checkpoint, app và R2 loader sẵn sàng. |

**Điểm cần nhớ:** app đã có loader tải workload JSON từ R2 và kiểm tra bằng `load_workload()`. Máy local chỉ đọc cấu hình trong `.streamlit/secrets.toml`; Secrets đã nhập trên Streamlit Cloud không tự đồng bộ về máy tính. Khi có workload Philly local trong `workload/philly/`, lựa chọn Philly vẫn hiện mà không cần R2.

## Checklist triển khai theo thứ tự

| Bước | Bạn làm gì | Cách làm / kết quả cần thấy |
| --- | --- | --- |
| 1. Chọn checkpoint | Chọn một `best.pt` để làm policy demo | Dùng đúng checkpoint muốn trình bày; không chép cả thư mục checkpoint của mọi seed. |
| 2. Chuẩn bị thư mục policy | Đặt checkpoint và snapshot config cùng một thư mục policy trong `results/` | Ví dụ: `results/policy_1/checkpoints/best.pt` và `results/policy_1/config_snapshot.json`. Giữ đúng quan hệ này vì `app.py` tìm snapshot ở thư mục cha của thư mục chứa `best.pt`. |
| 3. Kiểm tra tải checkpoint | Chạy app local, chọn `Policy 1`, xác nhận không có lỗi khi nạp | App ép model sang CPU để chạy trên Community Cloud. Config snapshot phải khớp với checkpoint. |
| 4. Chuẩn bị Philly | Chọn các file workload Philly cần demo | Upload đúng các file JSON workload đã qua bước preprocess và có `header`/`jobs`/`content_hash`, không upload raw trace nếu app cần workload JSON đã xử lý. |
| 5. Tạo R2 bucket | Trong Cloudflare Dashboard mở **Storage & databases → R2 → Overview → Create bucket** | Đặt tên, tạo bucket private mặc định. Ví dụ tên bucket: `gpu-scheduling-workloads`. |
| 6. Tạo cấu trúc object | Upload trace workload vào R2 | Ví dụ: `philly/t6_2/test_profiles/philly_load_040.json`, `philly_load_065.json`, `philly_load_085.json`. Ghi lại đúng object key và dung lượng từng file. |
| 7. Tạo key chỉ đọc | Trong R2 → **Manage R2 API Tokens** tạo token giới hạn vào bucket vừa tạo | Chọn quyền **Object Read** (chỉ đọc), chỉ áp dụng cho bucket workload này. Lưu Access Key ID và Secret Access Key ngay lúc tạo; Cloudflare không hiển thị lại secret sau đó. Không tạo quyền ghi cho app. |
| 8. Ghi lại endpoint | Lấy S3 API endpoint từ trang R2 Overview | Dạng `https://<ACCOUNT_ID>.r2.cloudflarestorage.com`. Ghi thêm bucket name và object keys; endpoint không phải URL public của object. |
| 9. Cài thư viện R2 | `boto3` đã có trong `requirements.txt` | Giữ dependency này trong commit để Community Cloud cài SDK khi deploy. |
| 10. Dùng loader R2 | App đã tải object theo endpoint/bucket/key và cache jobs bằng `st.cache_data` | Đảm bảo object key bắt đầu từ `philly/...` như các ví dụ bên dưới. `load_workload()` kiểm tra định dạng/hash sau khi tải. |
| 11. Cấu hình Secrets local | Tạo `.streamlit/secrets.toml` trên máy để thử loader | Nội dung mẫu ở phần “Secrets”. Đảm bảo file này không được commit lên GitHub. |
| 12. Thử R2 local | Chạy app trên máy, mở Philly, chọn khoảng thời gian | Kiểm tra file tải về hợp lệ, số job trong khoảng thời gian hợp lý và không bị tải lại liên tục. |
| 13. Kiểm tra Git | Xem `git status` trước khi commit | `.gitignore` hiện bỏ qua toàn bộ `results/`. Nếu chọn lưu checkpoint trong `results/`, chỉ đưa đúng checkpoint và snapshot cần thiết vào Git bằng cách sửa whitelist trong `.gitignore` hoặc `git add -f` đúng các file đó. Không force-add cả thư mục. Không commit `secrets.toml`, raw Philly traces nếu đang dùng R2, virtualenv, cache hoặc log training không cần thiết. |
| 14. Push lên GitHub | Push branch/repo sẽ dùng cho app | Nếu repo public, mã nguồn và checkpoint trong đó đều công khai. Nếu muốn giữ repo riêng tư, kết nối Streamlit với quyền repo private. |
| 15. Tạo Streamlit app | Đăng nhập Streamlit Community Cloud bằng GitHub và chọn **Create app** | Chọn repository, branch, `app.py` ở root. Mở **Advanced settings** để chọn Python version tương thích với project và nhập Secrets. |
| 16. Deploy và xem log | Bấm Deploy, chờ build hoàn tất | Nếu build lỗi, đọc log bên phải; lỗi cài package thường do `requirements.txt`, lỗi import do cấu trúc package, lỗi nạp MARL thường do checkpoint/config. |
| 17. Kiểm thử link công khai | Mở URL `*.streamlit.app` ở cửa sổ riêng tư hoặc thiết bị khác | Thử Synthetic trước, sau đó thử MARL, baseline, Philly, Step/Play/Reset và CSV download. Xác nhận không lộ key trong giao diện/log. |
| 18. Cập nhật app | Sửa code ở GitHub rồi push | Community Cloud tự redeploy khi branch đã chọn có commit mới. Sau khi sửa Secrets, kiểm tra lại app từ Settings. |

## Secrets mẫu

Loader R2 cần đọc cấu hình dạng này qua `st.secrets`:

```toml
[r2]
account_id = "CLOUDFLARE_ACCOUNT_ID"
endpoint_url = "https://CLOUDFLARE_ACCOUNT_ID.r2.cloudflarestorage.com"
bucket = "gpu-scheduling-workloads"
access_key_id = "R2_READ_ONLY_ACCESS_KEY_ID"
secret_access_key = "R2_READ_ONLY_SECRET_ACCESS_KEY"
```

Khi deploy, dán nội dung tương ứng vào **App settings → Secrets** trên Streamlit. Không đặt key trong `app.py`, file config thường, `.env` đã commit, hay URL của GitHub. Nếu đổi key, cập nhật Secrets và thu hồi key cũ trong Cloudflare.

## Tự thiết lập Cloudflare R2 từng bước

Các bước này tạo nơi lưu workload. Chúng **không tự nối R2 vào app**; phần “loader R2” ở bảng triển khai vẫn phải được thêm và kiểm tra trước khi Philly có thể tải trong giao diện.

### A. Tạo bucket và đưa workload lên

1. Đăng nhập [Cloudflare Dashboard](https://dash.cloudflare.com/) và mở **Storage & databases → R2 Object Storage**.
2. Nếu Cloudflare yêu cầu bật/mua R2 cho tài khoản, hoàn tất bước đó. API token R2 chỉ tạo được sau khi R2 đã được kích hoạt.
3. Chọn **Create bucket**, đặt tên dễ nhớ, ví dụ `gpu-scheduling-workloads`, rồi tạo bucket. Để bucket ở chế độ **private**; không bật Public Development URL.
4. Mở bucket vừa tạo, chọn **Create folder** và tạo prefix `philly/t6_2/test_profiles` (hoặc upload trực tiếp với tên object có prefix đó).
5. Chọn **Upload**, kéo vào các workload JSON đã preprocess, ví dụ `philly_load_040.json`, `philly_load_065.json`, `philly_load_085.json`.
6. Kiểm tra danh sách object trong dashboard và ghi lại từng object key đầy đủ. Ví dụ key là `philly/t6_2/test_profiles/philly_load_040.json`; R2 hiển thị folder theo dấu `/`, nhưng key vẫn là tên đường dẫn đầy đủ.

### B. Tạo credentials chỉ đọc cho app

1. Ở trang **R2 Overview**, trong phần **Account Details**, bấm **Manage** cạnh **API Tokens**.
2. Chọn **Create Account API token** (hoặc user token nếu tài khoản của bạn yêu cầu quản lý theo user).
3. Đặt tên nhận diện, ví dụ `streamlit-gpu-scheduler-read`.
4. Trong quyền S3, chọn **Object Read** và giới hạn token vào đúng bucket `gpu-scheduling-workloads` nếu giao diện có lựa chọn bucket scope. App chỉ tải dữ liệu nên không cần quyền ghi.
5. Tạo token. Lưu cả **Access Key ID** và **Secret Access Key** ngay lúc này; secret chỉ được hiển thị một lần. Không chụp/chia sẻ ảnh chứa secret và không dán secret vào chat hay GitHub.
6. Ghi lại **Account ID** và **S3 API endpoint** ở trang R2 Overview. Endpoint mặc định có dạng `https://<ACCOUNT_ID>.r2.cloudflarestorage.com`. Nếu bạn chủ động tạo bucket theo jurisdiction riêng, dùng endpoint jurisdiction tương ứng thay vì endpoint mặc định.

### C. Thử cấu hình local trước khi deploy

1. Trong thư mục project, tạo `.streamlit/secrets.toml` (tạo thư mục `.streamlit` nếu chưa có) và điền cấu hình mẫu ở phần trên bằng thông tin thật của bạn.
2. Thêm `.streamlit/secrets.toml` vào `.gitignore` nếu chưa có; tuyệt đối không commit file này.
3. Cài dependency `boto3` vào môi trường app và thêm nó vào `requirements.txt`.
4. App dùng `boto3.client("s3", endpoint_url=..., aws_access_key_id=..., aws_secret_access_key=..., region_name="auto")` để tải object từ R2; `st.cache_data` giữ dữ liệu đã đọc giữa các lần rerun.
5. Chạy app local và thử chọn từng Philly workload. Chỉ tiếp tục khi tải file thành công, hash/định dạng hợp lệ, lọc khoảng thời gian hoạt động và số job hiện đúng.

### D. Đưa Secrets lên Streamlit Community Cloud

1. Sau khi tạo app trên Community Cloud, mở menu app → **Settings → Secrets**. Nếu đang tạo app lần đầu, có thể nhập ở **Advanced settings → Secrets**.
2. Dán nội dung TOML cùng cấu trúc `[r2]` ở trên, thay placeholder bằng credentials thật. Không thêm dấu ``` vào ô Secrets.
3. Lưu thay đổi để app khởi động lại. Mở log và kiểm tra app kết nối được R2; không in access key/secret ra log.
4. Mở link `*.streamlit.app` ở cửa sổ riêng tư, chọn Philly và xác nhận tải được workload. Nếu báo `AccessDenied`, kiểm tra token đã scope đúng bucket và quyền Object Read; nếu báo không tìm thấy object, kiểm tra bucket name và object key từng ký tự.
5. Nếu nghi ngờ key bị lộ, thu hồi token đó trong Cloudflare, tạo token đọc mới, rồi thay Secrets trên Streamlit.

Cloudflare hướng dẫn [upload object từ dashboard](https://developers.cloudflare.com/r2/objects/upload-objects/) và [tạo R2 API token](https://developers.cloudflare.com/r2/api/tokens/). Streamlit hướng dẫn [quản lý Secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management).

## Chọn private hay public cho R2

| Cách | Bảo vệ dữ liệu | Khi nào dùng |
| --- | --- | --- |
| **Private bucket + key chỉ đọc trong Streamlit Secrets** | Người dùng app không nhận trực tiếp credentials; app tải object từ server | Khuyến nghị cho app này, nhất là khi muốn kiểm soát quyền truy cập trace. Cần loader `boto3` như checklist. |
| **Public bucket qua `r2.dev` hoặc custom domain** | Ai biết URL object đều có thể tải; `r2.dev` có giới hạn và dành cho phát triển | Chỉ dùng nếu chấp nhận công khai hoàn toàn các trace. Không dùng `r2.dev` làm endpoint S3 hoặc đưa dữ liệu nhạy cảm lên đó. |

Public bucket không cần API key để tải HTTP object, nhưng app hiện vẫn cần code tải file từ URL. Custom domain giúp dùng các tính năng Cloudflare như cache/WAF; còn `r2.dev` là URL phát triển và bị rate-limit. Với trace Philly, private bucket là lựa chọn mặc định an toàn hơn.

## Trước khi bấm Deploy

- [ ] Checkpoint đã chọn chạy được local trên CPU.
- [ ] `config_snapshot.json` đúng với checkpoint và nằm đúng thư mục.
- [ ] `requirements.txt` cài được trong môi trường sạch.
- [ ] R2 loader và credentials đã được thử local (nếu dùng Philly từ R2).
- [ ] Secrets không nằm trong Git.
- [ ] Repo không chứa các training runs/checkpoints thừa hoặc trace nặng không định public.
- [ ] App chạy được toàn bộ luồng demo local: chọn workload, Step/Play/Reset, chạy hết và tải CSV.

## Tài liệu chính thức

- [Deploy app trên Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
- [Secrets cho Streamlit Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)
- [Kết nối GitHub với Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/connect-your-github-account)
- [Tạo bucket và credentials cho API S3-compatible của R2](https://developers.cloudflare.com/r2/get-started/s3/)
- [Cấu hình public bucket trên R2](https://developers.cloudflare.com/r2/buckets/public-buckets/)
