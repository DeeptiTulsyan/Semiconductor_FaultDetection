import os
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
dataset_path="C:\\Users\\ASUS\\Documents\\semiconductor_faultDetecttion\\archive\\WM811k_Dataset"
classes = os.listdir(dataset_path)
print(classes)
images = []
labels = []
for label, class_name in enumerate(classes):
    class_folder = os.path.join(dataset_path, class_name)

    for file_name in os.listdir(class_folder):
        file_path = os.path.join(class_folder, file_name)

        # Open image
        img = Image.open(file_path).convert("L")

        # Resize image (important for CNN)
        img = img.resize((64, 64))

        # Convert image to array
        img_array = np.array(img)

        images.append(img_array)
        labels.append(label)
#convert lists to numpy arrays
X = np.array(images)
y = np.array(labels)

print(X.shape)
print(y.shape)
X=X/255.0
print(X.min(),X.max())
import matplotlib.pyplot as plt

'''plt.figure(figsize=(4,4))
plt.imshow(X[0], cmap='gray')
plt.title(f"Label: {classes[y[0]]}")
plt.axis('off')
plt.show()'''
plt.figure(figsize=(10,6))

for i in range(6):
    plt.subplot(2,3,i+1)
    plt.imshow(X[i], cmap='gray')
    plt.title(classes[y[i]])
    plt.axis('off')

plt.tight_layout()
plt.show()
# cnn expects (samples, height, width, channels),so Prepare data for CNN (1 small change)
#-1 Means:“Python, automatically figure out how many images I have.” and for channels Grayscale image → 1 channel ,RGB image → 3 channels
X = X.reshape(-1, 64, 64, 1)
print(X.shape)



