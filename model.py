from tensorflow import keras
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import (preprocess_input, decode_predictions)
from PIL import Image
import numpy as np


IMG_SIZE = (160, 160)
Class_names = [
	"Майстер Уґвей",
	"Панда По",
	"Майстер Шіфу",
	"Тай-Лунг",
	"Тигриця",
]

def load_model():
	return keras.models.load_model("characters_model.keras")

def prepare_image(image: Image.Image):

	image = image.convert("RGB") # RGBA/сірі -> 3 канали
	image = image.resize(IMG_SIZE)
	array = keras.utils.img_to_array(image)
	array = np.expand_dims(array, axis=0) # (1, 160, 160, 3)
	return preprocess_input(array)

def predict(model, image: Image.Image, top=3):

	processed = prepare_image(image)
	preds = model.predict(processed, verbose=0)[0]
	top_indices = np.argsort(preds)[-top:][::-1]
	return [
		(i, Class_names[i], float(preds[i]))
		for i in top_indices
	]