import cv2
import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import  KMeans
image_path=r"C:\Users\User\Desktop\python\data\projectFrance\yolo\output_videos\croped_img11.jpg";
image=cv2.imread(image_path);
image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB);
plt.imshow(image);
plt.show()

#Take top of images
top_half_image=image[0:int(image.shape[0]/2),:];
plt.imshow(top_half_image)
plt.show()

#cluster Image
# Reshape the image into 2d array
image_2d = top_half_image.reshape(-1, 3)

# perform k-means clustering with 2 clusters
kmeans = KMeans(n_clusters=2, random_state=0)
kmeans.fit(image_2d)

# get the cluster labels
labels = kmeans.labels_

# reshape the labels into the orginal image shape
clustered_image = labels.reshape(top_half_image.shape[0], top_half_image.shape[1])

# Display the clustered image
plt.imshow(clustered_image)
plt.show()

corner_clusters = [clustered_image[0, 0], clustered_image[0, -1], clustered_image[-1, 0], clustered_image[-1, -1]]
non_player_cluster = max(set(corner_clusters), key=corner_clusters.count)
print(non_player_cluster)

player_cluster = 1-non_player_cluster
print(player_cluster)
kmeans.cluster_centers_[player_cluster]
print(
kmeans.cluster_centers_[player_cluster]
)
#out_put=  [176.39670469 242.68948035 140.51837769]