from django.shortcuts import render
from.forms import ImageUploadForm
from PIL import Image
import numpy as np
import os
import tensorflow as tf

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),  # people_counter/detector -> people_counter
    'static',
    'detector'  # this folder must exist inside static
)

MODEL_PATH=os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'models',
    'faster_rcnn_resnet50_v1_640x640_coco17_tpu-8',
    'faster_rcnn_resnet50_v1_640x640_coco17_tpu-8',
    'saved_model'
)
detection_model=tf.saved_model.load(MODEL_PATH)

# Create your views here.
def run_inference_for_single_image(model, image_np):
    input_tensor = tf.convert_to_tensor(image_np)
    input_tensor = input_tensor[tf.newaxis, ...]  # Add batch dim
    detections = model(input_tensor)
    num_detections = int(detections.pop('num_detections'))
    detections = {k: v[0, :num_detections].numpy() for k, v in detections.items()}
    detections['detection_classes'] = detections['detection_classes'].astype(np.int64)
    return detections

from PIL import ImageDraw

# After filtering person boxes, draw them on the image
def draw_boxes(image, boxes, width=3, color='red'):
    draw = ImageDraw.Draw(image)
    im_width, im_height = image.size
    for box in boxes:
        ymin, xmin, ymax, xmax = box
        left, right = xmin * im_width, xmax * im_width
        top, bottom = ymin * im_height, ymax * im_height
        draw.rectangle([left, top, right, bottom], outline=color, width=width)
    return image


def upload_image(request):
    count = None
    img_with_boxes = None
    if request.method == 'POST':
        form = ImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            image_file = form.cleaned_data['image']
            img = Image.open(image_file)
            img_np = np.array(img)

            detections = run_inference_for_single_image(detection_model, img_np)

            confidence_threshold = 0.3
            person_indices = np.where(
                (detections['detection_classes'] == 1) &
                (detections['detection_scores'] >= confidence_threshold)
            )[0]

            person_boxes = [detections['detection_boxes'][i] for i in person_indices]
            count = len(person_boxes)

            # Draw boxes on image
            img_with_boxes = draw_boxes(img, person_boxes)

            # Save or convert this image to serve or embed in template
            output_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                'static',
                'detector',
                'output.jpg'
            )
            img_with_boxes.save(output_path)
    else:
        form = ImageUploadForm()

    return render(request, 'detector/upload.html', 
                  {'form': form,
                    'count': count,
                      'image_with_boxes': 'detector/output.jpg' if img_with_boxes else None})