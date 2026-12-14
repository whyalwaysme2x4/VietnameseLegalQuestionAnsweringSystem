# Sửa reference câu 696 — goldfix696_v1

Giữ nguyên câu hỏi, domain và thứ tự 722 câu. Chỉ thay đáp án mẫu câu696; 721 hàng còn lại giữ nguyên theo nội dung parse CSV. File gốc được bảo toàn vì dataset hash và sample key đang gắn với checkpoint đã chạy.

**Câu hỏi:** Phân biệt lỗi vô ý vì quá tự tin & lỗi vô ý vì cẩu thả.

## Đáp án tham chiếu mới

Theo Điều 11 Bộ luật Hình sự trong corpus, hai trường hợp lỗi vô ý được phân biệt như sau:

1. Vô ý vì quá tự tin: Người phạm tội tuy thấy trước hành vi của mình có thể gây ra hậu quả nguy hại cho xã hội nhưng cho rằng hậu quả đó sẽ không xảy ra hoặc có thể ngăn ngừa được.

2. Vô ý vì cẩu thả: Người phạm tội không thấy trước hành vi của mình có thể gây ra hậu quả nguy hại cho xã hội, mặc dù phải thấy trước và có thể thấy trước hậu quả đó.

Điểm giống nhau: cả hai đều là trường hợp vô ý phạm tội. Điểm khác nhau: vô ý vì quá tự tin đã thấy trước khả năng xảy ra hậu quả nhưng tin rằng hậu quả không xảy ra hoặc có thể ngăn ngừa được; vô ý vì cẩu thả không thấy trước hậu quả, mặc dù phải thấy trước và có thể thấy trước hậu quả đó.

Nguồn: Điều11, văn bản100/2015/QH13 trong corpus hiện có. source_evidence.json khóa file/record và nội dung nguồn. rubric_696.json tách 5 ý cần có để kiểm tra, không thêm LLM judge hay thay công thức metric.

Đây là sửa gold sau khi đã quan sát baseline, không phải test độc lập mới. Không viết reference theo system_response và không giảm tiêu chí để nâng điểm. Chưa xác minh hiệu lực pháp luật hiện hành ngoài corpus.

Chỉ dùng điểm câu696 đã tính với reference mới khi báo cáo goldfix696_v1. Điểm696 cũ không còn áp dụng cho revision này. Không thay toàn bộ metric/không rerun722/API chỉ để sửa một reference.

CSV mới ở cùng thư mục; manifest.json lưu SHA256 cũ/mới và ánh xạ sample key cho696. Không đổi cấu hình runtime hoặc DATASET mặc định của runner cũ; khi đánh giá revision cần chọn rõ file mới và tách artifact/lineage.
