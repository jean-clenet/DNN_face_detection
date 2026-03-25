import cv2
import torch
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

mtcnn = MTCNN(image_size=160, margin=14, keep_all=True, device=device)
resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

data = torch.load('centroids.pt')
centroids = data['centroids'].to(device) # Shape: [8, 512]
class_names = data['classes']

DISTANCE_THRESHOLD = 1.0 # If distance > 1.0, it's a stranger

cap = cv2.VideoCapture(0)
print("Pipeline A Active: Euclidean Distance. Press 'q' to exit.")

while True:
    success, frame = cap.read()
    if not success: break

    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    boxes, _ = mtcnn.detect(img_pil)

    if boxes is not None:
        faces_tensor = mtcnn.extract(img_pil, boxes, save_path=None)
        if faces_tensor is not None:
            faces_tensor = faces_tensor.to(device)
            
            with torch.no_grad():
                live_embeddings = resnet(faces_tensor) # Shape: [N, 512]
            
            for i, box in enumerate(boxes):
                live_vec = live_embeddings[i].unsqueeze(0) # [1, 512]
                
                # Calculate Euclidean distance to all 8 centroids
                distances = torch.cdist(live_vec, centroids).squeeze()
                
                # Find the closest one
                min_dist, class_id = torch.min(distances, dim=0)
                dist_val = min_dist.item()
                
                if dist_val < DISTANCE_THRESHOLD:
                    name = class_names[class_id.item()]
                    label = f"{name} (Dist: {dist_val:.2f})"
                    color = (0, 255, 0)
                else:
                    label = f"Unknown (Dist: {dist_val:.2f})"
                    color = (0, 0, 255)
                
                x1, y1, x2, y2 = [int(b) for b in box]
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    cv2.imshow('Pure FaceNet (Euclidean)', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()