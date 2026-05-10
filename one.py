import json
import numpy as np
import nltk
from nltk.stem import PorterStemmer
import random
import speech_recognition as sr
import pyttsx3

# -------------------------
# Step 1: NLTK setup
# -------------------------
nltk.download('punkt')
stemmer = PorterStemmer()

def tokenize(sentence):
    return nltk.word_tokenize(sentence)

def stem(word):
    return stemmer.stem(word.lower())

def bag_of_words(tokenized_sentence, vocabulary):
    sentence_words = [stem(word) for word in tokenized_sentence]
    bag = np.zeros(len(vocabulary), dtype=np.float32)
    for idx, w in enumerate(vocabulary):
        if w in sentence_words:
            bag[idx] = 1
    return bag

# -------------------------
# Step 2: Load JSON intents
# -------------------------
with open("train.json", "r", encoding="utf-8") as f:
    data = json.load(f)

all_words = []
tags = []
xy = []

ignore_words = ['?', '!', '.', ',']

for intent in data["intents"]:
    tag = intent["tag"]
    tags.append(tag)
    for pattern in intent["patterns"]:
        tokenized = tokenize(pattern)
        all_words.extend(tokenized)
        xy.append((tokenized, tag))

all_words = sorted(set([stem(w) for w in all_words if w not in ignore_words]))
tags = sorted(set(tags))

X_train = []
y_train = []

for (pattern_sentence, tag) in xy:
    bow = bag_of_words(pattern_sentence, all_words)
    X_train.append(bow)
    y_train.append(tags.index(tag))

X_train = np.array(X_train)
y_train = np.array(y_train)

print(f"Vocabulary size: {len(all_words)}, Number of intents: {len(tags)}")

# -------------------------
# Step 3: Simple Neural Network (NumPy)
# -------------------------
class SimpleNN:
    def __init__(self, input_size, hidden_size, output_size):
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))
        self.lr = 0.1

    def softmax(self, z):
        exp = np.exp(z - np.max(z))
        return exp / np.sum(exp, axis=1, keepdims=True)

    def relu(self, x):
        return np.maximum(0, x)

    def relu_derivative(self, x):
        return (x > 0).astype(float)

    def forward(self, X):
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = self.relu(self.Z1)
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = self.softmax(self.Z2)
        return self.A2

    def backward(self, X, y, output):
        m = X.shape[0]
        y_one_hot = np.zeros_like(output)
        y_one_hot[np.arange(m), y] = 1

        dZ2 = output - y_one_hot
        dW2 = np.dot(self.A1.T, dZ2) / m
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m

        dA1 = np.dot(dZ2, self.W2.T)
        dZ1 = dA1 * self.relu_derivative(self.Z1)
        dW1 = np.dot(X.T, dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m

        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2

    def train(self, X, y, epochs=1000):
        for i in range(epochs):
            output = self.forward(X)
            self.backward(X, y, output)
            if (i+1) % 100 == 0:
                loss = -np.sum(np.log(output[np.arange(len(y)), y])) / len(y)
                print(f"Epoch {i+1}/{epochs}, Loss: {loss:.4f}")

    def predict(self, X):
        output = self.forward(X)
        return np.argmax(output, axis=1), np.max(output, axis=1)

# -------------------------
# Step 4: Train the model
# -------------------------
input_size = len(all_words)
hidden_size = 32
output_size = len(tags)

model = SimpleNN(input_size, hidden_size, output_size)
print("\nTraining chatbot model...")
model.train(X_train, y_train, epochs=1000)
print("Training finished!\n")

# -------------------------
# Step 5: Initialize voice engine
# -------------------------
engine = pyttsx3.init()
engine.setProperty('rate', 160)
engine.setProperty('volume', 1.0)

recognizer = sr.Recognizer()

def speak(text):
    engine.say(text)
    engine.runAndWait()  # no stop() here

# -------------------------
# Step 6: Prediction function
# -------------------------
def predict_class(sentence):
    tokens = tokenize(sentence)
    bow = bag_of_words(tokens, all_words).reshape(1, -1)
    probabilities = model.forward(bow)[0]

    CONFIDENCE_THRESHOLD = 0.3
    max_prob = max(probabilities)
    predicted_index = np.argmax(probabilities)

    if max_prob < CONFIDENCE_THRESHOLD:
        return "unknown"
    else:
        return tags[predicted_index]

def get_response(tag):
    for intent in data["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])
    return "I'm not sure I understood that."

# -------------------------
# Step 7: Text + Voice Chat Loop
# -------------------------
print("Chatbot is running! You can type or speak. Say/type 'quit' to exit.\n")

while True:
    mode = input("Press Enter to speak or type your message: ").strip()

    # Voice input
    if mode == "":
        with sr.Microphone() as source:
            print("Listening...")
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio = recognizer.listen(source)
            try:
                user_input = recognizer.recognize_google(audio)
                print(f"You said: {user_input}")
            except sr.UnknownValueError:
                print("Sorry, I did not understand that.")
                speak("Sorry, I did not understand that.")
                continue
            except sr.RequestError:
                print("Speech recognition service is not available.")
                speak("Speech recognition service is not available.")
                continue
    else:
        # Text input
        user_input = mode

    if user_input.lower() == "quit":
        speak("Goodbye!")
        print("Assistant: Goodbye!")
        break

    # Predict and respond
    tag = predict_class(user_input)
    response = get_response(tag)
    print(f"Assistant: {response}")
    speak(response)
