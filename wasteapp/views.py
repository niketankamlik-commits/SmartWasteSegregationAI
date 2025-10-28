from django.shortcuts import render
from django.http import JsonResponse
from tensorflow.keras.models import load_model
from PIL import Image, ImageOps
import numpy as np
from django.views.decorators.csrf import csrf_exempt

MODEL_PATH = "wasteapp/ml/waste_classifier_model.h5"
model = load_model(MODEL_PATH)
CLASS_NAMES = ["biodegradable", "non-biodegradable"]

def index(request):
    return render(request, 'index.html')

@csrf_exempt
def predict_waste(request):
    if request.method == 'POST' and request.FILES.get('image'):
        img_file = request.FILES['image']
        try:
            img = Image.open(img_file).convert("RGB")
            width, height = img.size
            patch_size = model.input_shape[1]  # assuming square input

            # Count patches for each class
            counts = {"biodegradable": 0, "non-biodegradable": 0}

            for top in range(0, height, patch_size):
                for left in range(0, width, patch_size):
                    box = (left, top, min(left + patch_size, width), min(top + patch_size, height))
                    patch = img.crop(box)
                    patch = ImageOps.fit(patch, (patch_size, patch_size))
                    patch_array = np.expand_dims(np.array(patch)/255.0, axis=0)

                    pred = model.predict(patch_array)[0][0]
                    class_idx = 1 if pred > 0.5 else 0
                    counts[CLASS_NAMES[class_idx]] += 1

            # Determine final prediction
            if counts["biodegradable"] > 0 and counts["non-biodegradable"] > 0:
                if counts["biodegradable"] > counts["non-biodegradable"]:
                    class_name = f"Contains both types, mostly biodegradable ({counts['biodegradable']} vs {counts['non-biodegradable']})"
                elif counts["non-biodegradable"] > counts["biodegradable"]:
                    class_name = f"Contains both types, mostly non-biodegradable ({counts['non-biodegradable']} vs {counts['biodegradable']})"
                else:
                    class_name = f"Contains both types equally ({counts['biodegradable']} vs {counts['non-biodegradable']})"
            elif counts["biodegradable"] > 0:
                class_name = "Biodegradable"
            else:
                class_name = "Non-biodegradable"

            return JsonResponse({"prediction": class_name})

        except Exception as e:
            return JsonResponse({"error": str(e)}, status=400)

    return JsonResponse({"error": "Send a POST request with image file under field 'image'."}, status=400)
