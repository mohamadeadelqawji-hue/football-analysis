from ultralytics import YOLO
model=YOLO(r"C:\Users\User\Downloads\model_good_footbal\weights\best.pt")
model.predict(r"C:\Users\User\Desktop\python\data\projectFrance\yolo\input_video_football.mp4",save=True)

