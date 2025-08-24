import cv2 as cv
import os
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
import joblib 

img_size = 64 
DIR = r"C:\Users\Vyom Patel\OneDrive\Desktop\AI\Simpson Recognition\simpsons_dataset"

characters = ["homer_simpson", "bart_simpson", "marge_simpson", "lisa_simpson", "maggie_simpson"]

data = []
labels = []

for people in characters:
    path = os.path.join(DIR, people)
    label = characters.index(people)

    for img in os.listdir(path):
        img_path = os.path.join(path, img)
        img_array = cv.imread(img_path)

        if img_array is None:
            continue

        img_array = cv.resize(img_array, (img_size, img_size))
        data.append(img_array)
        labels.append(label)

data = np.array(data)
labels = np.array(labels)

print("Dataset shape:", data.shape)
print("Labels shape:", labels.shape)

winSize = (img_size, img_size)
blockSize = (16, 16)
blockStride = (8, 8)
cellSize = (8, 8)
nbins = 9

hog = cv.HOGDescriptor(winSize, blockSize, blockStride, cellSize, nbins)

features = []
for img in data:
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY) 
    h = hog.compute(gray)
    features.append(h)

features = np.array(features, dtype=np.float32)
features = features.reshape(len(data), -1)

print("Feature shape:", features.shape)

X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size=0.2, random_state=42)

# clf = SVC(kernel="linear", probability=True)
# clf.fit(X_train, y_train)
clf = joblib.load("simpsons_svm.pkl")
print("Accuracy on test set:", clf.score(X_test, y_test))

# joblib.dump(clf, "simpsons_svm.pkl")

img = cv.imread("Marge3.jpg")
if img is None:
    print("Test image not found")
    exit()

face = cv.resize(img, (img_size, img_size))
gray = cv.cvtColor(face, cv.COLOR_BGR2GRAY)
h = hog.compute(gray).reshape(1, -1)

pred = clf.predict(h)[0]
prob = clf.predict_proba(h).max()
# img = cv.resize(img, None, fx=2, fy=2, interpolation=cv.INTER_LINEAR)
cv.putText(img, f"{characters[pred]} ({prob:.2f})", (30, 50), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

cv.imshow("Simpsons Recognition", img)
cv.waitKey(0)
cv.destroyAllWindows()
