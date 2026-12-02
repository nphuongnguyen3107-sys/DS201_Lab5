# DS201 · Lab 5: Transformer Encoder cho Phân loại và Gán nhãn chuỗi

Bài tập thực hành **DS201 – Deep Learning trong Khoa học Dữ liệu** (Phần C): xây dựng mô hình **Transformer Encoder 3 lớp** (post-norm, positional encoding hình sin) từ đầu bằng PyTorch cho hai bài toán NLP tiếng Việt:

1. **Bài 1 – Phân loại domain**: Bộ dữ liệu **UIT-ViOCD** (`4` nhãn `domain`: `app`, `cosmetic`, `fashion`, `mobile`).
2. **Bài 2 – Gán nhãn chuỗi (NER)**: Bộ dữ liệu **PhoNER_COVID19** (bản syllable, `21` nhãn BIO, `10` loại thực thể).
3. **Bài 3\* (a) – So sánh mở rộng**: Thử nghiệm bỏ positional encoding (`use_pe=False`) trên bài toán NER và đối chiếu kết quả với Bài 2.

## Cấu trúc thư mục

- `Lab5.ipynb`: Notebook hoàn chỉnh (đã chạy toàn bộ trên GPU và giữ nguyên output).
- `BaoCao.docx`: Báo cáo trình bày thiết lập thí nghiệm, kết quả và nhận xét chi tiết.
- `.gitignore`: Loại trừ thư mục `data/`, checkpoint `.pt` và các file tạm.

> **Lưu ý:** Thư mục `data/` không được đưa lên GitHub; khi chạy `Lab5.ipynb`, dữ liệu sẽ tự động tải về và kiểm tra checksum SHA-256.

## Cấu hình mô hình & huấn luyện

| Thông số | Giá trị |
| --- | --- |
| Kiến trúc | Transformer Encoder 3 lớp, post-norm, positional encoding hình sin |
| `d_model` / `heads` / `d_ff` | `256` / `8` / `1024`, `dropout = 0.1` |
| Tối ưu hóa | AdamW (`lr = 3e-4`, `weight_decay = 0.01`), `batch_size = 32`, `clip_grad_norm = 1.0` |
| Huấn luyện | Tối đa `15` epoch, dừng sớm khi F1 dev không tăng sau `3` epoch (`seed = 42`) |
| Độ đo chính | Bài 1: `macro-F1`; Bài 2 & 3\*: F1 mức thực thể (`seqeval`, `strict`, `IOB2`) |

## Kết quả thực nghiệm

| Bài | Độ đo | F1 dev | F1 test | Số tham số | Giây/epoch |
| --- | --- | :---: | :---: | :---: | :---: |
| Bài 1. Phân loại domain | macro-F1 | `0.8530` | `0.8736` | `3,076,612` | `3.23` |
| Bài 2. NER | F1 thực thể | `0.6755` | `0.6633` | `2,985,493` | `3.74` |
| Bài 3\*. NER không PE | F1 thực thể | `0.6783` | `0.6641` | `2,985,493` | `3.45` |

## Cài đặt & chạy lại

```bash
pip install torch numpy pandas matplotlib scikit-learn seqeval
```

Mở `Lab5.ipynb` và chạy tuần tự từ đầu đến cuối (**Restart Kernel & Run All**).
