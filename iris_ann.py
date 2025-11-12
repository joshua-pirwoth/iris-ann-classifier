# iris_ann: Odongo Joshua Pirwoth 21/U/14289/PS

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense

# 1. Load the dataset
file_path = r"C:\Users\MR.OKECH\Desktop\Joshua\BIST\BIST Year 3 (Systems Development)\Year 3 Sem1\AI\Intelligent Systems ANN Coursework\Iris ANN\Iris.csv"
data = pd.read_csv(file_path)

# 2. Prepare features and labels
X = data[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']].values
y = data['Species'].values

# Encode species labels to integers
encoder = LabelEncoder()
y = encoder.fit_transform(y)

# 3. Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 5. Build the ANN
model = Sequential([
    Dense(10, activation='relu', input_shape=(4,)),
    Dense(8, activation='relu'),
    Dense(3, activation='softmax')  # 3 classes
])

# 6. Compile the model
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# 7. Train the model
model.fit(X_train, y_train, epochs=100, batch_size=5, verbose=1)

# 8. Evaluate model on test set
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"\nModel Accuracy: {accuracy*100:.2f}%\n")

# 9. Predict first 5 samples from test set
predictions = model.predict(X_test[:5])
predicted_classes = encoder.inverse_transform(predictions.argmax(axis=1))
print("Predicted classes for first 5 test samples:", predicted_classes)
print("Actual classes for first 5 test samples   :", encoder.inverse_transform(y_test[:5]))

# 10. Save the model in recommended Keras format
model.save("iris_ann_model.keras")
print("\nModel saved as 'iris_ann_model.keras'")

# --- In future, to load the model ---
# loaded_model = load_model("iris_ann_model.keras")
# predictions = loaded_model.predict(X_test[:5])
