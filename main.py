import numpy as np 
import cv2
from utils import read_video, save_video
from trackers import Tracker
from team_assigner import TeamAssigner
from player_ball_assigner import PlayerBallAssigner
def main():
    # 1. قراءة إطارات الفيديو
    video_path = r"C:\Users\User\Desktop\python\data\projectFrance\yolo\input_video_football.mp4"
    video_frames = read_video(video_path)
    
    # 2. استخراج التتبعات (Tracks) من الموديل
    model_path = r"C:\Users\User\Downloads\model_good_footbal\weights\best.pt"
    tracker = Tracker(model_path)
    tracks = tracker.get_object_tracks(video_frames)
    tracks["ball"]=tracker.interpolate_ball_positions(tracks["ball"])
    # 3. تهيئة مصنف الفرق (Team Assigner)
    team_assigner = TeamAssigner()
    
    # تأمين اختيار أول إطار يحتوي فعلياً على لاعبين لتحديد ألوان الفرق بنجاح
    first_frame_with_players = 0
    for frame_num, player_track in enumerate(tracks["players"]):
        if len(player_track) > 0:
            first_frame_with_players = frame_num
            break
            
    # تدريب الـ K-means لمعرفة لوني الفريقين الأساسيين
    team_assigner.assign_team_color(video_frames[first_frame_with_players], tracks["players"][first_frame_with_players])
    
    # 4. تعيين الفريق واللون لكل لاعب في كل الإطارات
    for frame_num, player_track in enumerate(tracks['players']):
        for player_id, track in player_track.items():
            team = team_assigner.get_player_team(video_frames[frame_num],   
                                                 track['bbox'],
                                                 player_id)
            tracks['players'][frame_num][player_id]['team'] = team 
            tracks['players'][frame_num][player_id]['team_color'] = team_assigner.team_colors[team]

    # 5. إضافة المواقع وإعداد مصفوفة التحكم بالكرة (حل مشكلة الـ NameError)
    tracker.add_position_to_tracks(tracks)
    team_ball_control = np.ones(len(video_frames)) # مصفوفة وهمية مؤقتة للاستحواذ ليعمل الرسم بدون أخطاء
     
     
     #Assigner ball
  # ===== Assigner ball =====
    team_ball_control = []
    player_assigner = PlayerBallAssigner()
    
    for frame_name, player_track in enumerate(tracks["players"]):
        # التأكد من وجود الكرة في هذا الإطار لتفادي الـ KeyError
        if 1 in tracks["ball"][frame_name] and 'bbox' in tracks["ball"][frame_name][1]:
            ball_bbox = tracks["ball"][frame_name][1]['bbox']
            assigned_player = player_assigner.assign_ball_to_player(player_track, ball_bbox)
        else:
            assigned_player = -1 # الكرة غير موجودة في هذا الإطار
            
        if assigned_player != -1:
            tracks["players"][frame_name][assigned_player]["has_ball"] = True
            team_ball_control.append(tracks["players"][frame_name][assigned_player]["team"])
        else:
            # إذا كانت القائمة فارغة (في الإطارات الأولى)، نضع قيمة افتراضية وهي 1
            if len(team_ball_control) == 0:
                team_ball_control.append(1)
            else:
                # إذا لم تكن فارغة، نأخذ استحواذ الإطار السابق
                team_ball_control.append(team_ball_control[-1])
                
    team_ball_control = np.array(team_ball_control)
        
        
        
        
        
    # 6. رسم البيانات على الفيديو وحفظه
    output_video_frames = tracker.draw_annotations(video_frames, tracks, team_ball_control)
    save_video(output_video_frames, "output_videos/output512_video.avi")

if __name__ == "__main__":
    main()