import os
import re
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score


def clean_text_anti_leakage(text: str) -> str:
    if not isinstance(text, str):
        return ""
    # Loại bỏ tên hãng thông tấn / địa điểm đầu bài gây rò rỉ dữ liệu (vd: "WASHINGTON (Reuters) - ")
    text = re.sub(r"^[A-Z\s,.-]+\([A-Za-z\s]+\)\s*-\s*", "", text)
    text = re.sub(r"\(Reuters\)", "", text, flags=re.IGNORECASE)
    # Loại bỏ URL, thẻ HTML và ký tự đặc biệt
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text


def load_data(data_dir: str = "data") -> pd.DataFrame:
    # Ưu tiên đọc theo cấu trúc thư mục dữ liệu phổ biến
    fake_path = os.path.join(data_dir, "Fake.csv")
    true_path = os.path.join(data_dir, "True.csv")
    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")

    if os.path.exists(fake_path) and os.path.exists(true_path):
        df_fake = pd.read_csv(fake_path)
        df_true = pd.read_csv(true_path)
        df_fake["label"] = 1
        df_true["label"] = 0
        df = pd.concat([df_fake, df_true], ignore_index=True)
    elif os.path.exists(train_path) and os.path.exists(test_path):
        df = pd.concat([pd.read_csv(train_path), pd.read_csv(test_path)], ignore_index=True)
    else:
        csv_files = [f for f in os.listdir(data_dir) if f.endswith(".csv")]
        if not csv_files:
            raise FileNotFoundError(f"Khong tim thay file .csv trong thu muc '{data_dir}'")
        df = pd.read_csv(os.path.join(data_dir, csv_files[0]))

    # Chuẩn hóa tên cột (xóa khoảng trắng thừa và đưa về chữ thường)
    df.columns = df.columns.str.strip().str.lower()
    return df


def main():
    print("[1/4] Dang nap du lieu goc...")
    df = load_data("data")
    print("Danh sach cot hien co:", df.columns.tolist())

    print("[2/4] Dang lam sach chong Data Leakage & xoa trung lap...")
    title_col = next((c for c in ["title", "headline"] if c in df.columns), None)
    text_col = next((c for c in ["text", "content", "article", "statement"] if c in df.columns), None)

    if text_col is None:
        raise KeyError(f"Khong tim thay cot noi dung ('text'). Cac cot hien co: {df.columns.tolist()}")

    if title_col:
        raw_content = df[title_col].fillna("") + " " + df[text_col].fillna("")
    else:
        raw_content = df[text_col].fillna("")

    df["clean_text"] = raw_content.apply(clean_text_anti_leakage)
    df = df[df["clean_text"].str.len() > 0].drop_duplicates(subset=["clean_text"]).reset_index(drop=True)

    # Chuẩn hóa cột nhãn (label) về dạng số 0/1
    label_col = next((c for c in ["label", "target", "class", "is_fake"] if c in df.columns), None)
    if label_col is None:
        raise KeyError(f"Khong tim thay cot nhan ('label'). Cac cot hien co: {df.columns.tolist()}")

    if df[label_col].dtype == object:
        label_map = {"fake": 1, "real": 0, "true": 0, "false": 1}
        mapped = df[label_col].astype(str).str.strip().str.lower().map(label_map)
        df["label_num"] = mapped if not mapped.isna().any() else df[label_col].astype("category").cat.codes
    else:
        df["label_num"] = df[label_col].astype(int)

    print("[3/4] Dang chia tap du lieu & huan luyen mo hinh...")
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["label_num"],
        test_size=0.2,
        random_state=42,
        stratify=df["label_num"],
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1, 2), stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, random_state=42)),
    ])
    pipeline.fit(X_train, y_train)

    print("[4/4] Dang danh gia & luu mo hinh...")
    y_pred = pipeline.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred))

    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, "models/fake_news_model.pkl")
    print("Hoan tat! Da luu mo hinh tai: models/fake_news_model.pkl")


if __name__ == "__main__":
    main()