# Football Video Analytics System ⚽🤖

A comprehensive Computer Vision and Deep Learning pipeline designed to track and analyze football (soccer) matches from video streams. The system automatically detects and tracks players, referees, and the ball, clusters teams based on jersey colors using unsupervised learning, and computes real-time, cumulative ball possession statistics.

## 🚀 Key Features

- **Advanced Object Tracking:** Leverages the `YOLO` object detection model coupled with `ByteTrack` (`supervision.ByteTrack`) to maintain persistent identities (`Track IDs`) for players, referees, and the ball across frames.
- **Automated Team Assignment:** Extracts player jersey colors from the upper half of their bounding boxes and uses `K-Means Clustering` to automatically group players into two distinct teams without any manual label configuration.
- **Ball Position Interpolation:** Resolves temporary ball occlusion or missed detections by applying linear interpolation and backward filling via `Pandas` DataFrames.
- **Ball Control & Possession Analytics:** Computes the geometric distance between the ball and the players' feet. If a player is within a proximity threshold (70 pixels), they are flagged as possessing the ball, updating the live team possession metrics.
- **Professional Visual Annotations:** Renders sleek visual enhancements including dynamic ellipses under players (color-coded by team), track ID tags, and indicator triangles over the referees, the ball, and the active ball-carrier.

---

## 📂 Project Structure

```text
├── trackers/
│   └── tracker.py             # YOLO inference, ByteTrack updates, and multi-layered video annotation
├── team_assigner/
│   └── team_assigner.py       # K-Means clustering for jersey color extraction and team grouping
├── player_ball_assigner/
│   └── player_ball_assigner.py # Proximity-based logic to assign ball possession to a player
├── utils/
│   ├── __init__.py            # Clean internal module exports
│   ├── video_utils.py         # Utility functions for sequential frame reading and writing via OpenCV
│   └── bbox_utils.py          # Geometric math (centers, widths, pixel distances, and foot positions)
├── color_assignment.py        # Experimental script for prototyping K-Means clustering on cropped images
└── main.py                    # Core execution script orchestration the entire analysis pipeline
```
