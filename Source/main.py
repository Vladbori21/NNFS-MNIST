import numpy as np
import pygame
import cv2
from tensorflow.keras.datasets import mnist
import model as md

np.random.seed(42)

(X_train, y_train), (X_test, y_test) = mnist.load_data()

X_train = X_train.reshape(60000, 784) / 255
X_test = X_test.reshape(10000, 784) / 255

idx = np.arange(len(X_train))
np.random.shuffle(idx)

X_train = X_train[idx]
y_train = y_train[idx]

model = md.Model()

model.add(md.Layer_Dense(784, 128))
model.add(md.Activation_ReLU())

model.add(md.Layer_Dense(128, 64))
model.add(md.Activation_ReLU())

model.add(md.Layer_Dense(64, 10))

model.set(
    loss=md.SoftMax_CrossEntropy(),
    optimizer=md.Adam()
)

model.finalize()

model.train(X_train, y_train, epochs=10, print_every=1, batch_size=128, learning_rate=0.001, beta_2=0.999)


test_predictions = model.predict(X_test)
test_accuracy = np.mean(test_predictions == y_test)
print('test_accuracy: ', test_accuracy)



pygame.init()

WIDTH, HEIGHT = 740, 740
screen = pygame.display.set_mode((WIDTH, HEIGHT))
screen.fill((0, 0, 0))

drawing = False
running = True

print('To predict press SPACE, to clear screen press C')

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.MOUSEBUTTONDOWN:
            drawing = True

        if event.type == pygame.MOUSEBUTTONUP:
            drawing = False

        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_c:
                screen.fill((0, 0, 0))

            if event.key == pygame.K_SPACE:

                pixels = pygame.surfarray.array3d(screen)
                pixels = np.transpose(pixels, (1, 0, 2))
                pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)


                coords = cv2.findNonZero(pixels)
                if coords is not None:
                    x, y, w, h = cv2.boundingRect(coords)

                    digit = pixels[y:y+h, x:x+w]

                    side = max(w, h)
                    pad_h = (side - h) // 2
                    pad_w = (side - w) // 2
                    digit = cv2.copyMakeBorder(digit, pad_h, pad_h, pad_w, pad_w,
                                            cv2.BORDER_CONSTANT, value=0)


                    digit = cv2.resize(digit, (18, 18), interpolation=cv2.INTER_AREA)
                    digit = cv2.copyMakeBorder(digit, 5, 5, 5, 5,
                                            cv2.BORDER_CONSTANT, value=0)
                else:
                    digit = cv2.resize(pixels, (28, 28))

                _, digit = cv2.threshold(digit, 50, 255, cv2.THRESH_BINARY)

                input_data = digit.reshape(1, 784).astype(np.float32) / 255.0
                res = model.predict(input_data)

                print(f"Result: {res}")


    if drawing:
        x, y = pygame.mouse.get_pos()
        pygame.draw.circle(screen, (255, 255, 255), (x, y), 25)

    pygame.display.update()

pygame.quit()
exit()
