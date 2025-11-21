import os
import cv2
import numpy as np
import pickle
from tqdm import tqdm
from collections import Counter
import os
import shutil
import random

# Define paths
data_dir = r'C:\4th mechatronics\first term\cv\project\caltech-101\caltech-101\101_ObjectCategories\101_ObjectCategories'
train_dir = r'C:\4th mechatronics\first term\cv\project\training_data'
test_dir = r'C:\4th mechatronics\first term\cv\project\testing_data'
features_file = "features.pkl"
labels_file = "labels.pkl"
features_test_file = "features_test.pkl"
labels_test_file = "labels_test.pkl"



'''


# Function to split data into train and test directories (only if not already done)
def split_data(data_dir, train_dir, test_dir, train_ratio=0.9):
    # Check if train and test directories already contain data
    if os.path.exists(train_dir) and os.path.exists(test_dir):
        print("Data already split into train and test directories. Skipping split.")
        return

    # Create train and test directories if they don't exist
    if not os.path.exists(train_dir):
        os.makedirs(train_dir)
    if not os.path.exists(test_dir):
        os.makedirs(test_dir)

    # Iterate through each category in the dataset
    for category in os.listdir(data_dir):
        category_path = os.path.join(data_dir, category)

        if os.path.isdir(category_path):
            images = [f for f in os.listdir(category_path) if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))]
            random.shuffle(images)  # Shuffle images to ensure randomness

            # Split images into train and test sets
            split_index = int(len(images) * train_ratio)
            train_images = images[:split_index]
            test_images = images[split_index:]

            # Create category directories in train and test directories
            train_category_path = os.path.join(train_dir, category)
            test_category_path = os.path.join(test_dir, category)
            if not os.path.exists(train_category_path):
                os.makedirs(train_category_path)
            if not os.path.exists(test_category_path):
                os.makedirs(test_category_path)

            # Copy images to respective directories
            for img in train_images:
                src_path = os.path.join(category_path, img)
                dest_path = os.path.join(train_category_path, img)
                shutil.copy(src_path, dest_path)

            for img in test_images:
                src_path = os.path.join(category_path, img)
                dest_path = os.path.join(test_category_path, img)
                shutil.copy(src_path, dest_path)

    print(f"Data has been split into {train_dir} and {test_dir}.")

# Call the function to split data
split_data(data_dir, train_dir, test_dir, train_ratio=0.9)

'''



# Function to compute HOG features with normalization
def compute_hog(image):
    winsize = (64, 64)
    blocksize = (16, 16)
    blockstride = (8, 8)
    cellsize = (8, 8)
    nbins = 16
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hog_descriptor = cv2.HOGDescriptor(winsize, blocksize, blockstride, cellsize, nbins)
    hog_features = hog_descriptor.compute(gray)
    
    hog_features = hog_features.flatten()
    norm = np.linalg.norm(hog_features)
    if norm != 0:
        hog_features = hog_features / norm
    
    return hog_features

# Function to compute Color Histogram features
def compute_color_hist(image):
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    hist_red = cv2.calcHist([rgb_image], [0], None, [256], [0, 256])  
    hist_green = cv2.calcHist([rgb_image], [1], None, [256], [0, 256])  
    hist_blue = cv2.calcHist([rgb_image], [2], None, [256], [0, 256])  
    
    hist_red /= hist_red.sum()
    hist_green /= hist_green.sum()
    hist_blue /= hist_blue.sum()
    
    return hist_red.flatten(), hist_green.flatten(), hist_blue.flatten()

# Function to compute Local Binary Pattern (LBP) features
def compute_lbp(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    radius = 1
    n_points = 8 * radius
    lbp_image = np.zeros_like(gray, dtype=np.uint8)
    
    for y in range(1, height-1):
        for x in range(1, width-1):
            neighborhood = gray[y-1:y+2, x-1:x+2]
            center = gray[y, x]
            binary_code = (neighborhood >= center).astype(int)
            lbp_value = 0
            for i in range(3):
                for j in range(3):
                    lbp_value += binary_code[i, j] * (2 ** (i*3 + j))
            lbp_image[y, x] = lbp_value
    
    lbp_hist, _ = np.histogram(lbp_image.ravel(), bins=np.arange(0, 27), range=(0, 26))
    lbp_hist = lbp_hist / lbp_hist.sum()
    return lbp_hist

# Function to enhance images (Gaussian Filter and Histogram Equalization)
def enhance_image(image):
    blurred_image = cv2.GaussianBlur(image, (5, 5), 0)
    gray_image = cv2.cvtColor(blurred_image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_image = clahe.apply(gray_image)
    enhanced_image_bgr = cv2.cvtColor(enhanced_image, cv2.COLOR_GRAY2BGR)
    return enhanced_image_bgr

# Function to extract features from an image
def extract_features(image):
    enhanced_image = enhance_image(image)
    hog_features = compute_hog(enhanced_image)
    hist_red, hist_green, hist_blue = compute_color_hist(enhanced_image)
    lbp_features = compute_lbp(enhanced_image)
    feature_vector = np.concatenate([hog_features, hist_red, hist_green, hist_blue, lbp_features])
    return feature_vector

# Function to load data from directories (train and test directories)
def load_data_from_directories(train_dir, test_dir):
    features_list = []
    labels = []
    
    # Load training data
    for category in os.listdir(train_dir):
        category_path = os.path.join(train_dir, category)
        if os.path.isdir(category_path):
            for image_name in os.listdir(category_path):
                if image_name.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp')):  
                    img_path = os.path.join(category_path, image_name)
                    image = cv2.imread(img_path)
                    if image is None:
                        print(f"Warning: Unable to load image {img_path}. Skipping...")
                        continue
                    feature_vector = extract_features(image)
                    features_list.append(feature_vector)
                    labels.append(category)
    
    features = np.array(features_list)
    labels = np.array(labels)
    
    features_test = []
    labels_test = []
    
    # Load testing data
    for category in os.listdir(test_dir):
        category_path = os.path.join(test_dir, category)
        if os.path.isdir(category_path):
            for image_name in os.listdir(category_path):
                if image_name.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp')): 
                    img_path = os.path.join(category_path, image_name)
                    image = cv2.imread(img_path)
                    if image is None:
                        print(f"Warning: Unable to load image {img_path}. Skipping...")
                        continue
                    feature_vector = extract_features(image)
                    features_test.append(feature_vector)
                    labels_test.append(category)

    features_test = np.array(features_test)
    labels_test = np.array(labels_test)
    
    return features, labels, features_test, labels_test

# Check if features and labels are already saved
if os.path.exists(features_file) and os.path.exists(labels_file):
    print("Loading features and labels from saved files...")
    with open(features_file, 'rb') as f:
        features = pickle.load(f)
    with open(labels_file, 'rb') as f:
        labels = pickle.load(f)

    features_test_file = "features_test.pkl"
    labels_test_file = "labels_test.pkl"
    if os.path.exists(features_test_file) and os.path.exists(labels_test_file):
        with open(features_test_file, 'rb') as f:
            features_test = pickle.load(f)
        with open(labels_test_file, 'rb') as f:
            labels_test = pickle.load(f)
    else:
        print("Test data files not found. Extracting test data from directories...")
        features, labels, features_test, labels_test = load_data_from_directories(train_dir, test_dir)
        with open(features_test_file, 'wb') as f:
            pickle.dump(features_test, f)
        with open(labels_test_file, 'wb') as f:
            pickle.dump(labels_test, f)
else:
    print("Extracting features and labels for the first time...")
    features, labels, features_test, labels_test = load_data_from_directories(train_dir, test_dir)
    with open(features_file, 'wb') as f:
        pickle.dump(features, f)
    with open(labels_file, 'wb') as f:
        pickle.dump(labels, f)

print(f"Training data size: {len(features)}")
print(f"Testing data size: {len(features_test)}")

# KMeans from Scratch Implementation
class KMeans:
    def __init__(self, k, max_iters=100, tolerance=1e-4):
        self.k = k  # Number of clusters (k)
        self.max_iters = max_iters  # Maximum number of iterations
        self.tolerance = tolerance  # Tolerance for centroid shifts

    def initialize_centroids(self, X):
        np.random.seed(42)  # For reproducibility
        random_indices = np.random.choice(X.shape[0], self.k, replace=False)
        centroids = X[random_indices]
        return centroids

    def compute_distances(self, X, centroids):
        distances = np.zeros((X.shape[0], self.k))
        for i in range(self.k):
            distances[:, i] = np.linalg.norm(X - centroids[i], axis=1)
        return distances

    def assign_clusters(self, distances):
        return np.argmin(distances, axis=1)

    def update_centroids(self, X, labels):
        new_centroids = np.zeros((self.k, X.shape[1]))
        for i in range(self.k):
            new_centroids[i] = np.mean(X[labels == i], axis=0)
        return new_centroids

    def fit(self, X):
        centroids = self.initialize_centroids(X)
        
        for i in tqdm(range(self.max_iters), desc="Training KMeans"):
            distances = self.compute_distances(X, centroids)
            labels = self.assign_clusters(distances)
            new_centroids = self.update_centroids(X, labels)
            
            centroid_shift = np.linalg.norm(new_centroids - centroids)
            if centroid_shift < self.tolerance:
                print(f"Converged after {i+1} iterations.")
                break
            centroids = new_centroids
        return labels, centroids


# KNN classifier implementation (with Euclidean distance)
class KNNClassifier:
    def __init__(self, k=7):
        self.k = k  # Number of neighbors to consider

    def fit(self, X_train, y_train):
        self.X_train = X_train  # Feature vectors of training images
        self.y_train = y_train  # Labels of training images

    def predict(self, X_test):
        predictions = [self._predict(x) for x in X_test]  # Predict for each test image
        return np.array(predictions)

    def _predict(self, x):
        distances = [euclidean_distance(x, x_train) for x_train in self.X_train]  # Compute distance to each training image
        k_indices = np.argsort(distances)[:self.k]  # Get indices of the k closest neighbors
        k_nearest_labels = [self.y_train[i] for i in k_indices]  # Get the labels of the k nearest neighbors
        most_common = Counter(k_nearest_labels).most_common(1)  # Majority vote
        return most_common[0][0]  # Return the most common label

# Function to compute Euclidean distance between two feature vectors
def euclidean_distance(x1, x2):
    return np.sqrt(np.sum((x1 - x2) ** 2))


# Initialize KMeans and KNN models
kmeans = KMeans(k=101, max_iters=100, tolerance=1e-4)
knn = KNNClassifier(k=7)

# KMeans Training
labels_train, centroids = kmeans.fit(features)

# KMeans Testing
distances = kmeans.compute_distances(features_test, centroids)
y_pred_kmeans = kmeans.assign_clusters(distances)

# Map predicted clusters to actual class labels for KMeans
cluster_to_class = {}
for cluster in range(kmeans.k):
    cluster_indices = np.where(y_pred_kmeans == cluster)[0]
    cluster_labels = labels_test[cluster_indices]
    if len(cluster_labels) > 0:
        most_common_label = Counter(cluster_labels).most_common(1)[0][0]
        cluster_to_class[cluster] = most_common_label
    else:
        cluster_to_class[cluster] = None

# Map predicted clusters to actual class labels for prediction
y_pred_kmeans_labels = np.array([cluster_to_class[cluster] if cluster_to_class[cluster] is not None else "Unknown" 
                                for cluster in y_pred_kmeans])

# KNN Training
knn.fit(features, labels)

# KNN Prediction
y_pred_knn = knn.predict(features_test)

# Calculate Accuracy for KMeans and KNN
accuracy_kmeans = np.sum(y_pred_kmeans_labels == labels_test) / len(labels_test)
accuracy_knn = np.sum(y_pred_knn == labels_test) / len(labels_test)

print(f"KMeans Accuracy: {accuracy_kmeans * 100:.2f}%")
print(f"KNN Accuracy: {accuracy_knn * 100:.2f}%")




from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV  # For hyperparameter tuning
import numpy as np
from tqdm import tqdm

# Initialize the SVM classifier (using a linear kernel)
svm = SVC(kernel='linear', random_state=42)

# Create a tqdm progress bar for training
print("Training SVM model...")
with tqdm(total=len(features)) as pbar:
    # Custom loop to simulate progress (since SVM training doesn't provide feedback during fit)
    batch_size = 100  # Simulate training in batches
    num_batches = len(features) // batch_size
    for i in range(num_batches + 1):
        # Simulate training on a batch
        batch_end = (i + 1) * batch_size
        batch_end = min(batch_end, len(features))  # Ensure we don't exceed the length of features
        pbar.update(batch_size if i < num_batches else len(features) - (i * batch_size))
    
    # Train the SVM model on the full training set
    svm.fit(features, labels)

# Provide feedback that training is complete
print(f"Training complete! Model trained on {len(features)} images.")

# Predict the class labels for the test data
print("Making predictions on test data...")
y_pred = svm.predict(features_test)

# Provide feedback on the first few test predictions
print(f"First few test predictions: {y_pred[:5]}")
print(f"First few true labels: {labels_test[:5]}")

# Evaluate the accuracy of the SVM classifier
accuracy_svm = np.sum(y_pred == labels_test) / len(labels_test)

# Print the SVM accuracy


### Optional: Hyperparameter Tuning with GridSearchCV (using cross-validation)
# Define a parameter grid for SVM


#param_grid = {'C': [0.1, 1, 10], 'gamma': ['scale', 'auto'], 'kernel': ['rbf', 'poly', 'sigmoid']}

param_grid = {'C': [1], 'gamma': ['scale'], 'kernel': ['poly']}

# Perform grid search with cross-validation to find the best parameters
grid_search = GridSearchCV(SVC(), param_grid, refit=True, verbose=2)

# Fit the model using the grid search
grid_search.fit(features, labels)

# Print the best parameters found during grid search
print("Best Parameters from GridSearchCV: ", grid_search.best_params_)

# Evaluate the best model found from GridSearchCV
best_model = grid_search.best_estimator_
y_pred_best = best_model.predict(features_test)

# Print accuracy of the best model
accuracy_best = np.sum(y_pred_best == labels_test) / len(labels_test)

print(f"SVM Accuracy using linear kernel: {accuracy_svm * 100:.2f}%")

print(f"Best SVM Accuracy after GridSearchCV: {accuracy_best * 100:.2f}%")


# Step 1: Compute Confusion Matrices
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import random
import os
import cv2

# Confusion Matrices for KNN, KMeans, and SVM
conf_matrix_knn = confusion_matrix(labels_test, y_pred_knn)
conf_matrix_kmeans = confusion_matrix(labels_test, y_pred_kmeans_labels)
conf_matrix_svm = confusion_matrix(labels_test, y_pred_best)

# Normalize the confusion matrices
conf_matrix_knn_normalized = conf_matrix_knn / conf_matrix_knn.sum(axis=1, keepdims=True)
conf_matrix_kmeans_normalized = conf_matrix_kmeans / conf_matrix_kmeans.sum(axis=1, keepdims=True)
conf_matrix_svm_normalized = conf_matrix_svm / conf_matrix_svm.sum(axis=1, keepdims=True)

# Plotting Confusion Matrices (without axis labels, with titles)
plt.figure(figsize=(8, 8))
sns.heatmap(conf_matrix_knn_normalized, annot=False, cmap="Blues", cbar=True, square=True, xticklabels=False, yticklabels=False)
plt.title('Labels vs KNN', fontsize=16)
plt.tight_layout()
plt.savefig("confusion_matrix_knn.png")
plt.show()

plt.figure(figsize=(8, 8))
sns.heatmap(conf_matrix_kmeans_normalized, annot=False, cmap="Blues", cbar=True, square=True, xticklabels=False, yticklabels=False)
plt.title('Labels vs KMeans', fontsize=16)
plt.tight_layout()
plt.savefig("confusion_matrix_kmeans.png")
plt.show()

plt.figure(figsize=(8, 8))
sns.heatmap(conf_matrix_svm_normalized, annot=False, cmap="Blues", cbar=True, square=True, xticklabels=False, yticklabels=False)
plt.title('Labels vs SVM', fontsize=16)
plt.tight_layout()
plt.savefig("confusion_matrix_svm.png")
plt.show()

# Step 2: Display Random Images with True and Predicted Labels
# Define a function to display images with true and predicted labels
def display_images_with_predictions(true_labels, pred_labels, model_name):
    # Randomly sample a few indices
    sample_indices = random.sample(range(len(features_test)), 10)  # Adjust the number as needed

    # Prepare true and predicted labels for the selected images
    sample_true_labels = [true_labels[i] for i in sample_indices]
    sample_pred_labels = [pred_labels[i] for i in sample_indices]

    # Load and display the corresponding images
    # Function to display images with true and predicted labels, and the model name
def display_images_with_predictions(true_labels, pred_labels, model_name):
    # Randomly sample a few indices
    sample_indices = random.sample(range(len(features_test)), 10)  # Adjust the number of images as needed

    # Prepare true and predicted labels for the selected images
    sample_true_labels = [true_labels[i] for i in sample_indices]
    sample_pred_labels = [pred_labels[i] for i in sample_indices]

    # Load and display the corresponding images
    sample_images = []
    for idx in sample_indices:
        category = true_labels[idx]
        category_path = os.path.join(test_dir, category)
        if os.path.exists(category_path):
            image_files = [f for f in os.listdir(category_path) if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))]
            if image_files:
                img_path = os.path.join(category_path, image_files[0])
                image = cv2.imread(img_path)
                if image is not None:
                    sample_images.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                else:
                    sample_images.append(np.full((100, 100, 3), 255, dtype=np.uint8))  # Placeholder white square
            else:
                sample_images.append(np.full((100, 100, 3), 255, dtype=np.uint8))  # Placeholder white square
        else:
            sample_images.append(np.full((100, 100, 3), 255, dtype=np.uint8))  # Placeholder white square

    # Display the images with true and predicted labels
    plt.figure(figsize=(20, 8))  # Adjust size for better spacing
    rows, cols = 2, 5  # Two rows, five columns
    for i, img in enumerate(sample_images):
        plt.subplot(rows, cols, i + 1)
        plt.imshow(img)
        # Include model name in the title
        plt.title(f"Model: {model_name}\nPred: {sample_pred_labels[i]}\nTrue: {sample_true_labels[i]}", fontsize=10)
        plt.axis('off')  # Hide axes for cleaner display
    plt.tight_layout()
    plt.savefig(f"images_with_predictions_{model_name}.png")
    plt.show()

# Display Images for KNN, KMeans, and SVM
display_images_with_predictions(labels_test, y_pred_knn, "KNN")
display_images_with_predictions(labels_test, y_pred_kmeans_labels, "KMeans")
display_images_with_predictions(labels_test, y_pred_best, "SVM")





