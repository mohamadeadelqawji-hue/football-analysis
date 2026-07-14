from utils import read_video,save_video
from trackers import  Tracker
import numpy as np 
import cv2
def main():
  video_frames=read_video(r"C:\Users\User\Desktop\python\data\projectFrance\yolo\input_video_football.mp4")
  
  #Tracker
  tracker=Tracker(r"C:\Users\User\Downloads\model_good_footbal\weights\best.pt")
  tracks=tracker.get_object_tracks(video_frames)
  tracker.add_position_to_tracks(tracks)
    
  team_ball_control = np.ones(len(video_frames))
  
  #save crop images
  for track_id,player in tracks['players'][0].items():
    bbox=player
    frame=video_frames[0]
    cropped_image=frame[bbox[1]:bbox[3],bbox[0]:bbox[2]]
    cv2.imwrite("output_videos/croped_img.jpg",cropped_image);
    
  output_video_frames = tracker.draw_annotations(video_frames, tracks, team_ball_control)
  
  save_video(output_video_frames,"output_videos/output22_video.avi")
if __name__=="__main__":
  main()
  
  