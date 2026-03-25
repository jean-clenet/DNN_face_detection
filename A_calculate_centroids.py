import torch

data = torch.load('face_dataset.pt')
X_train = data['X']
y_train = data['y']
class_names = data['classes']

centroids = []

print("Calculating Mathematical Centroids...")
for i in range(len(class_names)):
    # Find all vectors belonging to person 'i'
    person_tensors = X_train[y_train == i]
    
    # Calculate the average vector (the exact center of their cluster)
    person_centroid = torch.mean(person_tensors, dim=0)
    centroids.append(person_centroid)

# Stack them into one matrix of shape [8, 512]
centroids_tensor = torch.stack(centroids)

torch.save({'centroids': centroids_tensor, 'classes': class_names}, 'centroids.pt')
print("Saved 8 Centroids to 'centroids.pt'")