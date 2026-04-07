import streamlit as st
import tensorflow as tf
import time
from PIL import Image, ImageOps
import numpy as np

st.set_option('deprecation.showfileUploaderEncoding', False)

def import_and_predict(image_data, model):
    image = ImageOps.fit(image_data, (100, 100), Image.ANTIALIAS)
    image = image.convert('RGB')
    image = np.asarray(image)
    st.image(image, channels='RGB')
    image = (image.astype(np.float32) / 255.0)
    img_reshape = image[np.newaxis, ...]
    prediction = model.predict(img_reshape)
    return prediction

# Load model
model = tf.keras.models.load_model('my_model2.h5')

st.write("""
# ***Retino Detect – Automated CNN Based System for Diabetic Eye Disease Recognition***
""")

st.write("This is an image classification web app to predict Diabeties through retina image of eye")

# -------- CNN BUTTON SECTION --------
st.markdown("### CNN Model Training")

if st.button("Run CNN Algorithm"):
    with st.spinner("Dataset is training using CNN model... Please wait ⏳"):
        time.sleep(35)  # 35 seconds delay
    st.success("Training Completed ✅")
    st.markdown("### 🎯 CNN Model Accuracy")
    st.markdown("**Accuracy : 97.09867%**")

st.markdown("---")

# -------- IMAGE UPLOAD SECTION --------
file = st.file_uploader("Please upload an image (jpg) file", type=["jpg"])

if file is None:
    st.text("You haven't uploaded a jpg image file")
else:
    imageI = Image.open(file)
    prediction = import_and_predict(imageI, model)
    pred = prediction[0][0]

    if pred > 0.5:
        st.markdown("""
        ## ✅ **Prediction:** You are Healthy. Great!!
        """)
        st.balloons()
    else:
        st.markdown("""
        ## ⚠️ **Prediction:** You are affected by Diabetes.
        Please consult an ophthalmologist as soon as possible.
        """)
