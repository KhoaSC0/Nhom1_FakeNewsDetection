# 🛡️ DT13 — Hệ Thống Phát Hiện Tin Giả (Fake News) & Tin Nhắn/Email Lừa Đảo

Đồ án học phần **Học Máy** — Lớp **IT24M** — **Nhóm 01** (Trường Đại học Đông Á).

## 👥 Thành Viên Nhóm 01
| Vai trò | Họ và tên | MSSV | Tệp tin phụ trách |
| :--- | :--- | :--- | :--- |
| SV1 (Data & Leader) / Bùi Anh Khoa / 107204  [ `data/`, `notebooks/01_eda_preprocessing.ipynb` ]
| SV2 (Modeling & Eval) / Trần Quốc Hương / 109169 [ `notebooks/02_modeling_evaluation.ipynb`, `src/train.py`, `models/` ]
| SV3 (App UI & Docs) / Bùi Nguyễn Hoàng Minh / 109045 [ `app.py`, `requirements.txt`, `README.md`, `report/` ]

## 📂 Cấu Trúc Thư Mục
- `data/`: Hướng dẫn tải bộ dữ liệu ISOT Kaggle và file `sample_test.csv`.
- `notebooks/`: `01_eda_preprocessing.ipynb` (EDA & chống Data Leakage) và `02_modeling_evaluation.ipynb` (Kinh điển vs Hiện đại).
- `src/train.py`: Script huấn luyện độc lập tái lập mô hình.
- `models/fake_news_model.pkl`: Pipeline tiền xử lý TF-IDF + mô hình phân lớp đã đóng gói.
- `app.py`: Ứng dụng Web Demo Streamlit 2 tab kèm Highlight từ khóa rủi ro.
- `report/`: Báo cáo khoa học `BaoCao_Nhom01.pdf`, `Slide_Nhom01.pdf` và thư mục biểu đồ `figures/`.

## 📊 Tóm Tắt Kết Quả Thực Nghiệm
| Mô hình | Nhóm thuật toán | Precision | Recall | F1-Score |
| :--- | :--- | :---: | :---: | :---: |
| TF-IDF + MultinomialNB | Kinh điển (CLO2) | 0.xxxx | 0.xxxx | 0.xxxx |
| TF-IDF + LogisticRegression | Kinh điển (CLO2) | 0.xxxx | 0.xxxx | 0.xxxx |
| TF-IDF + LinearSVC | Kinh điển (CLO2) | 0.xxxx | 0.xxxx | 0.xxxx |
| Embedding + Bi-LSTM | Hiện đại (CLO3) | 0.xxxx | 0.xxxx | 0.xxxx |

## 🖥️ Ảnh Chụp Giao Diện Demo
![Demo Highlight](report/figures/demo_tab1_highlight.png)

## 🚀 Hướng Dẫn Cài Đặt & Chạy Ứng Dụng
```bash
# 1. Tạo môi trường ảo và cài thư viện
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt

# 2. (Tùy chọn) Huấn luyện lại mô hình từ tập dữ liệu trong data/raw/
python src/train.py

# 3. Khởi chạy Web App Streamlit
streamlit run app.py