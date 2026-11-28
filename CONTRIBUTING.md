# Quy tắc làm việc chung

## 1. Cụm tuần tự, task đã gán sẵn

- Chỉ làm task của **cụm đang mở**, tức là cụm nhỏ nhất chưa qua cổng nghiệm thu (`python -m gpusched status`).
- Ai làm task nào: xem `docs/PHAN_CONG.md` (Thành viên 1 = phía Environment, Thành viên 2 = phía Learning).
  Bắt đầu task thì chuyển trạng thái trong `docs/PROGRESS.md` sang `Đang làm`. Đổi task cho nhau phải thống nhất trước.
- Mỗi task có phiếu trong `docs/clusters/CUM_x.md`: file được sửa, input/output, việc phải làm, test, định nghĩa "xong".
- Task xong khi: không còn `NotImplementedError("TODO(Cx) Tx.y")`, test của task đã bỏ `skip` và chạy thật,
  `pytest -q` xanh, **người còn lại đã review**.
- Qua cổng cụm: mọi task của cụm đã xong và `python -m gpusched status` cho cụm đó là 0 TODO / 0 skip.
  Ghi ngày qua cổng vào `docs/PROGRESS.md`.
- Được làm trước task của cụm sau **chỉ khi** task đó không phụ thuộc cụm đang mở (ghi rõ trong phiếu) và không có ai rảnh.

## 2. Ranh giới kiến trúc (không gắn với người)

| Thư mục | Phía | Được import |
|---|---|---|
| `contracts/` | Chung | Chỉ thư viện chuẩn |
| `sim/`, `baselines/`, `calibration/` | Environment | `contracts` + cùng phía |
| `learning/`, `workload/`, `eval/` | Learning | `contracts` + cùng phía |
| `experiments/` | Ghép | Tất cả |

`tests/test_import_boundaries.py` sẽ đỏ nếu vi phạm. Lý do giữ ranh giới: MARL và 4 baseline đi qua **cùng** simulator;
Learning chỉ thấy C2, không đọc hay sửa node/queue.

## 3. Đổi hợp đồng (`contracts/`)

1. Mở PR tên `CHANGE-xxx`: trường nào đổi, lý do, ảnh hưởng tới module nào.
2. Cả nhóm duyệt. Tăng `CONTRACT_VERSION` và ghi `docs/CONTRACT_CHANGELOG.md`.
3. Cập nhật golden fixtures và `contracts/examples.py` trong cùng PR.
- Simulator **cấp thừa**, Learning tự chọn dùng gì (thêm field rẻ hơn bớt field).
- Không đưa duration, remaining time hay thời điểm COMPLETE tương lai vào `DecisionPoint` (D07).

## 4. Nguyên tắc

- Đổi giá trị tham số thì sửa JSON trong `configs/`, không sửa code. Giá trị TUNE chưa ký thì không được ghi là "đã chốt".
- Không đổi `skip` thành test rỗng. Test phải kiểm đúng điều ghi trong docstring.
- Không báo cáo số liệu nào chưa có log, seed và workload hash.
- Một PR = một task. Dùng mẫu PR trong `.github/pull_request_template.md`.
