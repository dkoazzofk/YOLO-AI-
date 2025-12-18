import gradio as gr
from ultralytics import YOLO
import cv2
import tempfile
import os


model = YOLO('runs/detect/sports_detection/weights/best.pt')
#model = YOLO('runs/detect/sports_office_model/weights/best.pt')
def process_image(input_image):

    temp_img_path = "temp_input.jpg"
    input_image.save(temp_img_path)


    results = model.predict(source=temp_img_path, conf=0.5)


    annotated_frame = results[0].plot()


    annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)


    os.remove(temp_img_path)

    return annotated_frame_rgb

def process_video(input_video):
    import cv2
    import tempfile

    
    temp_output_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name

    
    cap = cv2.VideoCapture(input_video)

    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(temp_output_path, fourcc, fps, (width, height))

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        
        results = model.predict(frame, conf=0.5, verbose=False)

        
        annotated = results[0].plot()

        
        out.write(annotated)

    cap.release()
    out.release()

    return temp_output_path


with gr.Blocks() as demo:
    gr.Markdown("# Детектор спортивного инвентаря и офисной мебели")
    with gr.Tab("Изображение"):
        with gr.Row():
            image_input = gr.Image(type="pil", label="Входное изображение")
            image_output = gr.Image(label="Результат")
        image_button = gr.Button("Распознать")
        image_button.click(process_image, inputs=image_input, outputs=image_output)

    with gr.Tab("Видео"):
        with gr.Row():
            video_input = gr.Video(label="Входное видео")
            video_output = gr.Video(label="Результат")
        video_button = gr.Button("Обработать видео")
        video_button.click(process_video, inputs=video_input, outputs=video_output)
        gr.Markdown("Обработка видео находится в разработке.")

if __name__ == "__main__":
    demo.launch(share=True)  # share=True дает публичную ссылку
