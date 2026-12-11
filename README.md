# SMS Spam / Ham Classifier (Traditional NLP)

Dự án NLP truyền thống phân loại tin nhắn **Spam / Ham** trên bộ dữ liệu **SMS Spam Collection Dataset** (Kaggle / UCI), xây dựng gọn gàng trong một Jupyter Notebook duy nhất (`sms_spam_classifier.ipynb`) với pipeline chuẩn tránh data leakage.

## Cấu trúc thư mục

```text
.
├── data/
│   └── spam.csv                     # SMS Spam Collection Dataset (Kaggle, latin-1)
├── Images/
│   ├── eda_class_and_length.png     # Phân bố lớp & độ dài tin nhắn
│   ├── cv_model_comparison.png      # So sánh 3 mô hình qua Stratified 5-Fold CV
│   ├── confusion_matrix.png         # Confusion Matrix trên tập Test
│   └── top_keywords.png             # Top 15 từ khóa đặc trưng của Spam & Ham
├── models/
│   └── best_spam_classifier.pkl     # Pipeline TF-IDF + mô hình tốt nhất (joblib)
├── sms_spam_classifier.ipynb        # Notebook duy nhất chứa toàn bộ pipeline
├── requirements.txt                 # Thư viện cần thiết
├── .gitignore
└── README.md
```

## Quy trình thực hiện (Pipeline)

1. **Làm sạch bảng dữ liệu**: Đọc `data/spam.csv` (`encoding="latin-1"`), giữ `v1`/`v2` đổi thành `label`/`text`, loại bỏ 3 cột `Unnamed` thừa, kiểm tra missing (`0`) và loại bỏ `414` dòng trùng lặp (`5,572 → 5,158` mẫu) để tránh rò rỉ dữ liệu giữa Train và Test.
2. **EDA nhanh**: Phân tích mất cân bằng lớp (`Ham: 4,516 [87.55%]`, `Spam: 642 [12.45%]`) và phân bố độ dài tin nhắn (tin nhắn Spam trung bình dài gần gấp đôi Ham: `137.6` so với `70.4` ký tự).
3. **Làm sạch văn bản**: Hàm `clean_text()` chuyển chữ thường, loại bỏ URL, số, ký tự đặc biệt và khoảng trắng thừa.
4. **Chia Train / Test (80/20, `stratify`)**: Chia tập `4,126` Train / `1,032` Test **trước khi** vector hóa TF-IDF để tránh data leakage.
5. **So sánh 3 mô hình NLP truyền thống**: Gói `TfidfVectorizer` + mô hình trong `Pipeline`, đánh giá bằng **Stratified 5-Fold Cross-Validation** theo Precision, Recall và ưu tiên **F1-score lớp Spam**.
6. **Tinh chỉnh tham số (`GridSearchCV`)**: Tinh chỉnh mô hình tốt nhất (`LinearSVC`) và lưu toàn bộ `Pipeline` vào `models/best_spam_classifier.pkl` bằng `joblib`.
7. **Đánh giá & suy luận**: Báo cáo Classification Report, Confusion Matrix trên tập Test, trích xuất Top 15 từ khóa đặc trưng và kiểm thử hàm `predict_message(text)`.

## Kết quả thực nghiệm

### So sánh 3 mô hình (Stratified 5-Fold CV trên tập Train — lớp Spam)

| Model | Precision (Spam) | Recall (Spam) | F1-score (Spam) | F1 Std |
| :--- | :---: | :---: | :---: | :---: |
| **LinearSVC** | 0.9694 | **0.8521** | **0.9068** | 0.0046 |
| MultinomialNB | **1.0000** | 0.6575 | 0.7931 | 0.0175 |
| LogisticRegression | 0.9840 | 0.6069 | 0.7497 | 0.0378 |

### Kết quả sau tinh chỉnh (`GridSearchCV` + `LinearSVC`)

- **Tham số tốt nhất**: `tfidf__ngram_range=(1, 2)`, `tfidf__min_df=2`, `tfidf__sublinear_tf=True`, `clf__C=2.0`, `clf__class_weight=None`
- **Best 5-Fold CV F1 (Spam)**: `0.9183`
- **Kết quả trên tập Test (`1,032` mẫu — `904` Ham, `128` Spam)**:
  - **Accuracy**: `0.9855`
  - **Spam Precision**: `0.9748`
  - **Spam Recall**: `0.9062`
  - **Spam F1-score**: `0.9393`
  - **Ham F1-score**: `0.9917`

## Biểu đồ minh họa

### 1. Phân bố lớp & độ dài tin nhắn
![EDA Overview](Images/eda_class_and_length.png)

### 2. So sánh 3 mô hình (5-Fold CV)
![CV Model Comparison](Images/cv_model_comparison.png)

### 3. Confusion Matrix trên tập Test
![Confusion Matrix](Images/confusion_matrix.png)

### 4. Top 15 từ khóa đặc trưng của Spam & Ham
![Top Keywords](Images/top_keywords.png)

## Hướng dẫn cài đặt & chạy

```bash
# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 2. Cài đặt thư viện
pip install -r requirements.txt

# 3. Mở và chạy notebook
jupyter notebook sms_spam_classifier.ipynb
```

### Dùng nhanh mô hình đã lưu

```python
import re
import joblib

model = joblib.load("models/best_spam_classifier.pkl")

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()

msg = "CONGRATULATIONS! You won a FREE prize. Click to claim now!"
pred = model.predict([clean_text(msg)])[0]
print("SPAM" if pred == 1 else "HAM")
```
