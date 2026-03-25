import streamlit as st
import numpy as np
from PIL import Image
from src.face_recognition_logic import load_known_faces, detect_and_recognize_faces

st.set_page_config(page_title="人脸识别Web", page_icon=":camera:", layout="wide")

def main():
    st.title("📷 人脸识别Web应用 (hw03)")

    known_encs, known_names = load_known_faces("known_faces")

    uploaded = st.sidebar.file_uploader("上传图片", type=["jpg","jpeg","png"])

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📸 原始图片")
        if uploaded:
            img = Image.open(uploaded).convert("RGB")
            st.image(img, use_column_width=True)
        else:
            st.info("请左侧上传图片")

    with col2:
        st.subheader("✨ 识别结果")
        if uploaded and len(known_encs) > 0:
            res_img, names = detect_and_recognize_faces(np.array(img), known_encs, known_names)
            st.image(res_img, use_column_width=True)
            st.success("识别到: " + ", ".join(set(names)))
        elif uploaded:
            st.info("请在 known_faces 放几张照片")

if __name__ == "__main__":
    main()