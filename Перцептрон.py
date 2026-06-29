import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 0, 0, 1])  

print("Данные для обучения:")
for i in range(len(X)):
    print(f"  {X[i]} -> {y[i]}")
print()

weights = np.array([0.0, 0.0])
bias = 0.0
learning_rate = 0.01

print(f"Начальные веса: {weights}")
print(f"Начальное смещение: {bias}")
print()

def step_function(x):
    return 1 if x >= 0 else 0

def predict(x):
    linear_output = np.dot(x, weights) + bias
    return step_function(linear_output)
print("Начало обучения:")

for step in range(10):
    print(f"\nШаг {step + 1}")
    errors = 0
    
    for i in range(len(X)):
        pred = predict(X[i])
        error = y[i] - pred
        if error != 0:
            weights = (learning_rate * error * X[i]) + weights
            bias = (learning_rate * error) + bias
            errors += 1
            print(f"  Объект {X[i]} -> {pred} (надо {y[i]}) Не сошлось, меняем веса и смещение")
            print(f"    Веса: {weights}, смещение: {bias}")
        else:
            print(f"  Объект {X[i]} -> {pred} (надо {y[i]}) Сошлось!")
    
    if errors == 0:
        print(f"\n Все сошлось, остановились на шаге {step + 1}")
        break

print(f"Финальные веса: {weights}")
print(f"Финальное смещение: {bias}")
print()
