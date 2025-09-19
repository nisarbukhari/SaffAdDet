import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import qrcode
from io import BytesIO

# ================================
# Page Config (must be first)
# ================================
st.set_page_config(page_title="Saffron Adulteration Detector", page_icon="🌸", layout="wide")

# ================================
# Custom CSS Styling
# ================================
st.markdown("""
    <style>
    body {
        background: linear-gradient(to right, #f9f7f7, #dbe2ef);
        font-family: 'Segoe UI', sans-serif;
    }
    .title {
        color: #112d4e;
        text-align: center;
        font-size: 40px;
        font-weight: bold;
    }
    .subtitle {
        color: #3f72af;
        text-align: center;
        font-size: 22px;
        margin-bottom: 20px;
    }
    .result {
        font-size: 28px;
        text-align: center;
        font-weight: bold;
        margin-top: 20px;
    }
    .footer {
        text-align: center;
        color: gray;
        font-size: 14px;
        margin-top: 50px;
    }
    </style>
""", unsafe_allow_html=True)

# ================================
# Load Model (cached)
# ================================
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("best_densenet_saffron.keras")
    return model

model = load_model()

# ================================
# Helper Functions
# ================================
def predict_image(image):
    img = image.resize((224,224))
    img_array = np.array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)
    prediction = model.predict(img_array)
    class_idx = np.argmax(prediction)
    confidence = np.max(prediction)

    if class_idx == 0:
        return "Fake Saffron", confidence, "❌", "red"
    else:
        return "Real Saffron", confidence, "✅", "green"

def generate_qr(url):
    qr = qrcode.QRCode(box_size=6, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

# ================================
# Sidebar Menu
# ================================
menu = st.sidebar.radio(
    "📌 Navigate",
    ["Home", "About App", "Check Adulteration", "Check Using Mobile", "Contact Us"]
)

# ================================
# Menu 1: Home
# ================================
if menu == "Home":
    st.markdown("<div class='title'>🌸 Welcome to Saffron Adulteration Detector 🌸</div>", unsafe_allow_html=True)
    st.markdown("<div class='subtitle'>An AI-powered tool to verify the authenticity of Kashmiri saffron</div>", unsafe_allow_html=True)
    st.image("https://upload.wikimedia.org/wikipedia/commons/6/64/Saffron_Flowers.jpg", use_column_width=True)
    st.markdown("<p style='text-align:center; font-size:18px;'>Use the sidebar to explore the app.</p>", unsafe_allow_html=True)

# ================================
# Menu 2: About App
# ================================
elif menu == "About App":
    st.header("ℹ️ About This Application")
    st.write("""
    This application uses a **Deep Learning model (DenseNet169)** trained on saffron images 
    to distinguish between **Real and Adulterated saffron**.
    
    **Features:**
    - Upload an image of saffron to check its authenticity.
    - Get instant results with confidence score.
    - Use QR code to open app on your mobile and test directly.
    """)
    st.success("Developed for the National Summit on Artificial Intelligence")

# ================================
# Menu 3: Check Adulteration
# ================================
elif menu == "Check Adulteration":
    st.header("🔍 Check Saffron Adulteration")
    uploaded_file = st.file_uploader("Upload a saffron image", type=["jpg","jpeg","png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", use_column_width=True)

        label, confidence, icon, color = predict_image(image)
        st.markdown(
            f"<div class='result' style='color:{color};'>{icon} {label} ({confidence*100:.2f}%)</div>",
            unsafe_allow_html=True
        )

# ================================
# Menu 4: Check Using Mobile
# ================================
elif menu == "Check Using Mobile":
    st.header("📱 Check Saffron Adulteration using Your Phone")
    st.write("Scan the QR code below to open this app on your mobile device:")
    
    # Change localhost to public URL if deployed
    app_url = "http://localhost:8501"
    qr_img = generate_qr(app_url)
    st.image(qr_img, caption="Scan to Open", use_column_width=False)

# ================================
# Menu 5: Contact Us
# ================================
elif menu == "Contact Us":
    st.header("📬 Contact Us")
    st.write("""
    **Institution:** NIELIT Srinagar  
    **Project Lead:** Dr. [Your Name]  
    **Email:** your_email@example.com  
    **Phone:** +91-XXXXXXXXXX  

    We’d love to hear from you!  
    """)
    st.markdown("<div class='footer'>© 2025 NIELIT Srinagar | AI for Saffron Authenticity</div>", unsafe_allow_html=True)
