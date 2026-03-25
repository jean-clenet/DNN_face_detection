import os
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from torchvision import transforms
from PIL import Image

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu') #Adapting the hardware to the user's PC (if it has a GPU or not)
print(f"Using device: {device}")

#Preparing the models used in our program
mtcnn = MTCNN(image_size=160, margin=14, keep_all=False, device=device) #We use MTCNN to detect, crop and normalize the faces (we want a 160x160 input for FaceNet)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device) #We use a pre-trained FaceNet Algorithm 

#Randomly altering images to create an artificially bigger data pool
augmenter = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.RandomRotation(degrees=10)
])

dataset_path = 'dataset'
class_names = sorted(os.listdir(dataset_path)) #Reading each folders to have the class names (people)

X_data = []
y_data = []

print("Starting Feature Extraction & Augmentation...")

for label_idx, person_name in enumerate(class_names):
    person_dir = os.path.join(dataset_path, person_name)
    if not os.path.isdir(person_dir): continue
    
    valid_faces = 0
    for image_name in os.listdir(person_dir):
        img_path = os.path.join(person_dir, image_name)
        try:
            base_img = Image.open(img_path).convert('RGB')
            
            # Generate 10 variations of this single photo
            for i in range(10):
                aug_img = augmenter(base_img)
                face = mtcnn(aug_img)
                
                if face is not None:
                    with torch.no_grad():
                        embedding = resnet(face.unsqueeze(0).to(device))
                    X_data.append(embedding.cpu().squeeze().numpy())
                    y_data.append(label_idx)
                    valid_faces += 1
        except Exception as e:
            print(f"Error on {img_path}: {e}")
            
    print(f"[{person_name}] Generated {valid_faces} training vectors.")

torch.save({'X': torch.tensor(X_data), 'y': torch.tensor(y_data), 'classes': class_names}, 'face_dataset.pt')
print("\nSuccess! Saved augmented dataset to 'face_dataset.pt'")