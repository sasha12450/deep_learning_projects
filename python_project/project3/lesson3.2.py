import cv2
import numpy as np
import os


class ClearData:
    def __init__(self, blur, mx_blur, min_contrast):
        self.blur = blur
        self.mx_blur = mx_blur
        self.min_contrast = min_contrast
        self.cnt_normal_photo = 0
        self.cnt_remove_photo = 0
        self.dir = 'df/UTKFace/'

    def score_blur(self, path):
        img = cv2.imread(path,  cv2.IMREAD_GRAYSCALE)
        if img is None:
            return None
        
        lap = cv2.Laplacian(img, cv2.CV_64F).var()

        return lap > self.blur and lap < self.mx_blur, lap

    def check_contrast(self, path):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            return None
        
        contrast = np.std(img)
        return contrast > self.min_contrast
    
    def detect_border(self, path):
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        h, w = img.shape

        border_h = int(h * 0.1)
        border_w = int(w * 0.1)

        top = img[:border_h, :].mean()
        bottom = img[-border_h:, :].mean()
        left = img[:, :border_w].mean()
        right = img[:, -border_w:].mean()

        avg_border = img.mean()
        borders = [top, bottom, left, right]

        has_borders = all(
            (b > 240 and avg_border < 200) or 
            (b < 15 and avg_border > 50)       
            for b in borders
        )
        return has_borders == True

    def final_clear(self):
        for filename in os.listdir(self.dir):
            file_dir = os.path.join(self.dir, filename)

            score = self.score_blur(file_dir)
            contrast = self.check_contrast(file_dir)
            border = self.detect_border(file_dir)

            if score[0] == True and contrast == True and border == False:
                self.cnt_normal_photo += 1
            else:
                self.cnt_remove_photo += 1
                # os.remove(file_dir)
        return self.cnt_normal_photo, self.cnt_remove_photo

df = ClearData(blur=30, mx_blur=400,  min_contrast=40)
clear = df.final_clear()

print(f"Количество нормальных фотографий: {clear[0]}")
print(f"Количество не нормальных фотографий: {clear[1]}")

