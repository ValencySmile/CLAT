# -*- coding: utf-8 -*-

import os
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image


# 数据定义
class CataractDataset(Dataset):
    def __init__(self, image_list, transform=None):
        self.image_list = image_list
        self.transform = transform

    def __len__(self):
        return len(self.image_list)

    def __getitem__(self, idx):
        img_path, label = self.image_list[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label

# 划分数据集
def load_data_split(root_dir, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2):
    classes = ["Normal", "Cataract"]
    images = []
    for lbl, cls_name in enumerate(classes):
        cls_dir = os.path.join(root_dir, cls_name)
        if not os.path.isdir(cls_dir):
            raise FileNotFoundError(f"Directory {cls_dir} not found. Check dataset path.")
        for fname in os.listdir(cls_dir):
            if fname.lower().endswith(('.jpg', '.png', '.jpeg')):
                images.append((os.path.join(cls_dir, fname), lbl))
    random.shuffle(images)
    N = len(images)
    train_end = int(train_ratio * N)
    val_end = int((train_ratio + val_ratio) * N)
    train_list = images[:train_end]
    val_list = images[train_end:val_end]
    test_list = images[val_end:]
    return train_list, val_list, test_list

# Define image transformations
# We use ImageNet normalization
transform_train = transforms.Compose([
    transforms.Resize((224, 224)),       # resize to 224x224
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225])
])
transform_test = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                         std=[0.229, 0.224, 0.225])
])


# 模型定义
class LesionTransformerModel(nn.Module):
    def __init__(self, backbone_weights='DEFAULT'):
        super(LesionTransformerModel, self).__init__()
        # Load pre-trained Swin Transformer (tiny) as backbone
        self.backbone = models.swin_t(weights=getattr(models.Swin_T_Weights, backbone_weights))
        self.backbone.head = nn.Identity()
        
        # Lesion Localization
        embed_dim = self.backbone.norm.normalized_shape[0]  # dimension of transformer stage4 output
        self.attn_proj = nn.Linear(embed_dim, 1)
        
        # Lesion Constraint
        hidden_dim = embed_dim  # can adjust if needed
        self.mlp_plus = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, embed_dim)
        )
        self.mlp_minus = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, embed_dim)
        )
        
        # Lesion Refinement
        self.conv_up = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True)
        )
        self.conv_std = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True)
        )
        self.conv_dil = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True)
        )
        self.conv_fuse = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True)
        )
        
        # Final classification head
        self.classifier = nn.Linear(embed_dim * 3, 2)  # after concatenating F_stage4, F_up, F_out
        
    def forward(self, x):
        B = x.size(0)
        features = self.backbone.features(x)        
        features = self.backbone.norm(features)     
        features = features.permute(0, 3, 1, 2).contiguous()  # shape: (B, C, H, W)
        C, H, W = features.shape[1], features.shape[2], features.shape[3]
        
        # Flatten spatial tokens for attention (LL module)
        tokens = features.view(B, C, H*W)          
        tokens = tokens.permute(0, 2, 1)           
        # Compute attention scores for each token
        scores = self.attn_proj(tokens)            
        scores = scores.squeeze(-1)               
        
        # Select top-K tokens as lesion relevant
        # K = 30%
        N = H * W
        K = max(1, int(0.3 * N))
        # Get indices of top-K scores for each batch
        topk_scores, topk_idx = torch.topk(scores, K, dim=1)
        
        # Prepare containers for outputs of LC module
        E_plus_list = []
        E_minus_list = []
        
        # Prepare feature maps for refinement
        F_up_batch = []   
        F_out_batch = []  
        
        # Iterate over batch to apply selection and refinement per image
        for b in range(B):
            token_feats = tokens[b]    
            idx = topk_idx[b]          
            lesion_tokens = token_feats[idx]         
            mask = torch.ones(N, dtype=torch.bool, device=x.device)
            mask[idx] = False
            bg_tokens = token_feats[mask]            
            
            # Project through MLPs
            if lesion_tokens.shape[0] > 0:
                E_plus = self.mlp_plus(lesion_tokens)    
                E_plus_mean = E_plus.mean(dim=0, keepdim=True)  
            else:
                E_plus = torch.zeros((1, C), device=x.device)
                E_plus_mean = E_plus
            if bg_tokens.shape[0] > 0:
                E_minus = self.mlp_minus(bg_tokens)      
                E_minus_mean = E_minus.mean(dim=0, keepdim=True)  
            else:
                E_minus = torch.zeros((1, C), device=x.device)
                E_minus_mean = E_minus
            
            E_plus_list.append(E_plus_mean)    # collect mean embeddings
            E_minus_list.append(E_minus_mean)
            
            # Lesion Refinement:
            lesion_map = torch.zeros((C, H, W), device=x.device)
            for lin_idx in idx:
                row = (lin_idx // W).item()
                col = (lin_idx % W).item()
                lesion_map[:, row, col] = token_feats[lin_idx]  # place original token feature (or use E_plus? but original is fine)
            
            # Upsample lesion map by 2x
            F_lesion = lesion_map.unsqueeze(0)  
            F_up = nn.functional.interpolate(F_lesion, scale_factor=2, mode='bilinear', align_corners=False)
            F_up = self.conv_up(F_up)          
            # Fine-grained conv block
            F_std = self.conv_std(F_up)        
            F_dil = self.conv_dil(F_std)       
            F_out = self.conv_fuse(F_dil)      
            
            F_up_batch.append(F_up)
            F_out_batch.append(F_out)
        

        F_up_batch = torch.cat(F_up_batch, dim=0) if B>1 else F_up_batch[0]
        F_out_batch = torch.cat(F_out_batch, dim=0) if B>1 else F_out_batch[0]
        F_stage4_up = nn.functional.interpolate(features, scale_factor=2, mode='bilinear', align_corners=False)
        
        F_ref = torch.cat([F_stage4_up, F_up_batch, F_out_batch], dim=1)  
        F_ref_flat = torch.mean(F_ref, dim=(2, 3))  
        logits = self.classifier(F_ref_flat)       
        
        E_plus_mean = torch.cat(E_plus_list, dim=0)  
        E_minus_mean = torch.cat(E_minus_list, dim=0)  
        return logits, E_plus_mean, E_minus_mean

# 训练
def train_model(model, train_loader, val_loader, num_epochs=50, lr=1e-4, lambda_contrast=0.8):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model.to(device)
    backbone_params = list(model.backbone.parameters())
    other_params = [p for name, p in model.named_parameters() if "backbone" not in name]
    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": lr * 0.2},   
        {"params": other_params, "lr": lr}
    ], weight_decay=1e-4)
    criterion_cls = nn.CrossEntropyLoss(weight=torch.tensor([0.25, 0.75], device=device))
    
    best_val_f1 = 0.0
    best_model_state = None
    
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        # Training iteration
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits, E_plus_mean, E_minus_mean = model(images)
            # Classification loss
            loss_cls = criterion_cls(logits, labels)
            # Contrastive loss: mean cosine similarity between E+ and E- for each sample
            # Normalize the embeddings
            E_plus_norm = nn.functional.normalize(E_plus_mean, dim=1)
            E_minus_norm = nn.functional.normalize(E_minus_mean, dim=1)
            cos_sim = (E_plus_norm * E_minus_norm).sum(dim=1)  # dot product for each sample
            loss_cos = torch.mean(cos_sim)  # average cosine similarity
            # Total loss (minimize cosine similarity so we add it with weight)
            loss = loss_cls + lambda_contrast * loss_cos
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)
        
        # Compute average loss
        epoch_loss = running_loss / len(train_loader.dataset)
        
        # Validation
        model.eval()
        all_preds = []
        all_labels = []
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                logits, _, _ = model(images)
                probs = torch.softmax(logits, dim=1)
                preds = torch.argmax(probs, dim=1)
                all_preds.append(preds.cpu().numpy())
                all_labels.append(labels.cpu().numpy())
        all_preds = np.concatenate(all_preds)
        all_labels = np.concatenate(all_labels)
        # Compute validation accuracy and F1
        val_acc = np.mean(all_preds == all_labels)
        # Precision, Recall, F1 for class 'cataract' (label 1)
        # Avoid division by zero:
        tp = np.logical_and(all_preds == 1, all_labels == 1).sum()
        fp = np.logical_and(all_preds == 1, all_labels == 0).sum()
        fn = np.logical_and(all_preds == 0, all_labels == 1).sum()
        prec = tp / (tp + fp + 1e-8)
        rec  = tp / (tp + fn + 1e-8)
        val_f1 = 2 * prec * rec / (prec + rec + 1e-8)
        
        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_state = {k: v.cpu().clone() for k,v in model.state_dict().items()}
        
        print(f"Epoch {epoch+1}/{num_epochs} - Loss: {epoch_loss:.4f}, ValAcc: {val_acc:.4f}, ValF1: {val_f1:.4f}")
    
    # Load best model weights
    if best_model_state:
        model.load_state_dict(best_model_state)
    return model

# 测试集评估
def evaluate_model(model, test_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            logits, _, _ = model(images)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    acc = np.mean(all_preds == all_labels)
    tp = np.logical_and(all_preds == 1, all_labels == 1).sum()
    fp = np.logical_and(all_preds == 1, all_labels == 0).sum()
    fn = np.logical_and(all_preds == 0, all_labels == 1).sum()
    prec = tp / (tp + fp + 1e-8)
    rec  = tp / (tp + fn + 1e-8)
    f1   = 2 * prec * rec / (prec + rec + 1e-8)
    print(f"Test Accuracy: {acc*100:.2f}%")
    print(f"Precision: {prec*100:.2f}%, Recall: {rec*100:.2f}%, F1-score: {f1*100:.2f}%")
    return acc, prec, rec, f1

def infer_single(model, image_path):
    """Run inference on a single image and return predicted label and attention map."""
    model.eval()
    img = Image.open(image_path).convert('RGB')
    img_t = transform_test(img).unsqueeze(0)  
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    img_t = img_t.to(device)
    with torch.no_grad():
        logits, Eplus, Eminus = model(img_t)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred_label = int(np.argmax(probs))
        pred_conf = probs[pred_label]
        features = model.backbone.features(img_t)
        features = model.backbone.norm(features)
        features = features.permute(0, 3, 1, 2).contiguous()  
        B, C, H, W = features.shape
        tokens = features.view(B, C, H*W).permute(0, 2, 1)  
        scores = model.attn_proj(tokens).squeeze(-1)  
        attn_map = scores.view(H, W).cpu().numpy()
        attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)
    return pred_label, pred_conf, attn_map



if __name__ == '__main__':
    root_dir = "./cataractdataset"

    # 加载数据
    train_list, val_list, test_list = load_data_split(root_dir)
    train_data = CataractDataset(train_list, transform=transform_train)
    val_data = CataractDataset(val_list, transform=transform_test)
    test_data = CataractDataset(test_list, transform=transform_test)

    train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
    val_loader   = DataLoader(val_data, batch_size=16, shuffle=False)
    test_loader  = DataLoader(test_data, batch_size=16, shuffle=False)

    # 初始化模型
    model = LesionTransformerModel()

    # 训练模型
    model = train_model(model, train_loader, val_loader, num_epochs=50)

    # 测试集评估
    evaluate_model(model, test_loader)
    torch.save(model.state_dict(), "cataract_model.pth")
    
