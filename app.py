import streamlit as st
from PIL import Image
from model import load_model, predict

st.set_page_config(page_title="KungFu Panda Characters Image Classifier")
st.markdown("""
	<style>
		.stApp {
			background-color: #93c572;
			color: #3B2A1A !important;
		}
		.stApp h1, [data-testid="stFileUploader"] {
			color: #D2691E !important;
		}
	</style>
""", unsafe_allow_html=True)

@st.cache_resource # модель завантажується один раз
def get_model():
	return load_model()

st.title("Класифікація персонажів з мультфільму 'Кунг Фу Панда'")
st.write("Доступні класи:\n1. Майстер Уґвей\n2. Панда По\n3. Майстер Шіфу\n4. Тай-Лунг\n5. Тигриця")
st.write("Завантажте картинку для класифікації")

with st.spinner("Завантаження моделі..."):
	model = get_model()

uploaded_file = st.file_uploader("Завантажте JPG/PNG", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
	try:
		if uploaded_file.size == 0:
			raise ValueError("Завантажений файл порожній")

		image = Image.open(uploaded_file).convert("RGB")
		col1, col2, col3 = st.columns([1, 2, 1])
		with col2:
			st.image(image, caption="Завантажене зображення", width=400)
			with st.container(horizontal_alignment="center"):
				if st.button("Розпізнати", type="primary"):
					with st.spinner("Виконується класифікація..."):
						preds = predict(model, image)

					st.subheader("Результати:")
					for _, label, prob in preds:
						st.write(f"**{label}** – {prob*100:.2f}%")
						st.progress(float(prob))

	except UnidentifiedImageError:
		st.error("Файл не є зображенням у форматі JPG або PNG")

	except (ValueError, Exception) as e:
		st.error(f"Щось пішло не так: {e}")

