import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="DT13 - Phát Hiện Tin Giả & Lừa Đảo | Nhóm 01",
    page_icon="🛡️",
    layout="wide"
)

st.title("🛡️ Hệ Thống Phát Hiện Tin Giả (Fake News) & Tin Nhắn Lừa Đảo")
st.caption("Môn Học Máy — Lớp IT24M | Nhóm 01 (Khoa, Hương, Minh) | Đề tài DT13")


import pickle

@st.cache_resource
def load_pipeline():
    model_path = "models/fake_news_model.pkl"
    try:
        return joblib.load(model_path)
    except Exception:
        with open(model_path, "rb") as f:
            return pickle.load(f)


def clean_text_input(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = re.sub(r"^.*?\(Reuters\)\s*[-–—]\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\breuters\b", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"http\S+|www\S+|https\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


pipeline = load_pipeline()
# Tự lấy bước Vectorizer (bước đầu) và Classifier (bước cuối) để không bị lệch tên bước
vectorizer = pipeline.steps[0][1]
clf = pipeline.steps[-1][1]
vocab = vectorizer.vocabulary_
feature_names = vectorizer.get_feature_names_out()
coefs = clf.coef_[0]


def analyze_and_highlight(raw_text: str):
    cleaned = clean_text_input(raw_text)
    proba_fake = float(pipeline.predict_proba([cleaned])[0][1])

    tfidf_vec = vectorizer.transform([cleaned]).toarray()[0]
    tokens = re.findall(r"\w+|\W+", raw_text)
    scores = []
    for tok in tokens:
        w = tok.lower()
        if w in vocab:
            idx = vocab[w]
            scores.append(tfidf_vec[idx] * coefs[idx])
        else:
            scores.append(0.0)

    max_abs = max([abs(s) for s in scores] + [1e-6])
    html_parts = []
    for tok, sc in zip(tokens, scores):
        ratio = abs(sc) / max_abs
        if ratio < 0.15:
            html_parts.append(tok)
        else:
            alpha = min(0.75, 0.2 + 0.55 * ratio)
            color = f"rgba(231, 76, 60, {alpha:.2f})" if sc > 0 else f"rgba(46, 204, 113, {alpha:.2f})"
            html_parts.append(
                f'<span style="background-color:{color}; padding:2px 4px; border-radius:4px;" '
                f'title="Điểm đóng góp: {sc:+.4f}">{tok}</span>'
            )

    # Top 10 cụm từ (unigram + bigram) ảnh hưởng mạnh nhất
    nonzero_idx = np.where(tfidf_vec > 0)[0]
    contrib_list = [(feature_names[i], round(float(tfidf_vec[i] * coefs[i]), 5)) for i in nonzero_idx]
    contrib_df = pd.DataFrame(contrib_list, columns=["Từ / Cụm từ (n-gram)", "Trọng số đóng góp"])
    if not contrib_df.empty:
        contrib_df["Xu hướng"] = np.where(
            contrib_df["Trọng số đóng góp"] > 0, "🔴 Đẩy về Tin Giả", "🟢 Đẩy về Tin Thật"
        )
        contrib_df["abs"] = contrib_df["Trọng số đóng góp"].abs()
        contrib_df = contrib_df.sort_values("abs", ascending=False).head(10).drop(columns=["abs"])

    return proba_fake, "".join(html_parts), contrib_df


with st.sidebar:
    st.header("ℹ️ Thông tin mô hình")
    st.write("- **Pipeline:** TF-IDF (1-2 gram, `sublinear_tf=True`) + Logistic Regression")
    st.write("- **Chống Data Leakage:** Đã loại bỏ chuỗi nguồn báo (Reuters/URL)")
    st.write("- **Màu Highlight:**")
    st.markdown("  - 🔴 **Đỏ:** Từ khóa tăng rủi ro Tin giả / Lừa đảo")
    st.markdown("  - 🟢 **Xanh:** Từ khóa củng cố độ tin cậy Tin thật")
    threshold = st.slider("Ngưỡng cảnh báo rủi ro", 0.1, 0.9, 0.5, 0.05)

tab1, tab2 = st.tabs(["🔍 Dự báo đơn lẻ & Highlight rủi ro", "📂 Dự báo hàng loạt (CSV)"])

with tab1:
    st.markdown("**Chọn nhanh ví dụ mẫu (bao gồm 2 ca kiểm thử biên để phản biện):**")
    b1, b2, b3, b4 = st.columns(4)
    if b1.button("📰 Mẫu Tin Thật"):
        st.session_state["txt"] = (
            "A senior U.S. military official said on Tuesday that Republican lawmakers debated "
            "the national debt, tax reform, and net neutrality policies in Washington. Officials "
            "also said humanitarian aid for Myanmar refugees remains a national priority."
        )
    if b2.button("🚨 Mẫu Tin Giả Giật Tít"):
        st.session_state["txt"] = (
            "WATCH: Shocking video on July 17 shows Donald Trump, Jeff Sessions, and Michael Flynn "
            "panicking over the Mueller investigation! Just like Nixon, Trump is losing his job "
            "over these crazy incidents. Even David Letterman mocked him on September 13!"
        )
    if b3.button("⚠️ Ca Biên 1 (Văn phong nghiêm túc)"):
        st.session_state["txt"] = (
            "A senior national official said on Tuesday that the federal tax agency confirmed "
            "drinking warm salt water completely cures all viral infections within 24 hours."
        )
    if b4.button("⚠️ Ca Biên 2 (SMS lừa đảo / biến thể)"):
        st.session_state["txt"] = (
            "URGENT: Your b.a.n.k acc0unt is locked! Verify p.a.s.s.w.o.r.d and tr@nsfer fee "
            "immediately to claim your pr1ze."
        )



    user_text = st.text_area(
        "Dán tiêu đề + nội dung bài viết / SMS / Email cần kiểm chứng:",
        value=st.session_state.get("txt", ""),
        height=160
    )

    if st.button("🚀 Chạy phân tích rủi ro", type="primary"):
        if not user_text.strip():
            st.warning("Vui lòng nhập nội dung văn bản cần kiểm tra.")
        else:
            proba_fake, highlighted_html, top_df = analyze_and_highlight(user_text)

            c_left, c_right = st.columns([1, 2])
            if proba_fake >= threshold:
                c_left.error("🚨 NGHI NGỜ GIẢ MẠO / LỪA ĐẢO (FAKE)")
            else:
                c_left.success("✅ TIN ĐÁNG TIN CẬY (REAL)")

            c_right.metric("Thanh đo rủi ro giả mạo", f"{proba_fake * 100:.1f}%")
            c_right.progress(proba_fake)

            st.markdown("### 🖍️ Phân tích từ khóa ảnh hưởng trực tiếp trên đoạn văn")
            st.markdown(
                f'<div style="padding:16px; border:1px solid #d0d7de; border-radius:8px; '
                f'line-height:1.9; font-size:16px;">{highlighted_html}</div>',
                unsafe_allow_html=True
            )

            if not top_df.empty:
                st.markdown("#### Bảng Top 10 n-gram đóng góp mạnh nhất:")
                st.dataframe(top_df, use_container_width=True, hide_index=True)

with tab2:
    st.write("Tải file CSV dữ liệu kiểm thử (có sẵn file mẫu `data/sample_test.csv` trong repo).")
    up = st.file_uploader("Tải file CSV (yêu cầu có cột 'text')", type=["csv"])
    if up is not None:
        df_up = pd.read_csv(up)
        st.dataframe(df_up.head(), use_container_width=True)
        if "text" not in df_up.columns:
            st.error("File CSV bắt buộc phải có cột tên là 'text'.")
        elif st.button("🚀 Dự báo hàng loạt", type="primary"):
            raw_series = (
                df_up["title"].fillna("") + " " + df_up["text"].fillna("")
                if "title" in df_up.columns else df_up["text"].fillna("")
            )
            probs = pipeline.predict_proba(raw_series.apply(clean_text_input))[:, 1]
            df_up["Xac_Suat_Fake"] = np.round(probs, 4)
            df_up["Du_Bao"] = np.where(probs >= threshold, "Fake/Spam", "Real/Ham")

            m1, m2, m3 = st.columns(3)
            m1.metric("Tổng số dòng", len(df_up))
            m2.metric("Nghi ngờ Fake/Spam", int((probs >= threshold).sum()))
            m3.metric("Tin đáng tin cậy (Real)", int((probs < threshold).sum()))

            st.dataframe(df_up.head(20), use_container_width=True)
            st.download_button(
                "📥 Tải kết quả CSV",
                df_up.to_csv(index=False).encode("utf-8-sig"),
                "ket_qua_du_bao_nhom01.csv",
                "text/csv"
            )