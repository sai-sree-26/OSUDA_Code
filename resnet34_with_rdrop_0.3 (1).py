import os
import time
import random
from datetime import datetime
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image, ImageFile, UnidentifiedImageError
from torch.nn import functional as F
import numpy as np
from tqdm import tqdm
from torchsummary import summary
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
import torch.multiprocessing as mp
import shutil
import matplotlib.pyplot as plt
import types
import gc

# Allow loading truncated images
ImageFile.LOAD_TRUNCATED_IMAGES = True

def set_seed(seed=42):
    """
    Set seeds for reproducible results across all components
    """
    print(f"Setting random seed to {seed} for reproducibility")
    
    # Python random module
    random.seed(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # PyTorch CPU
    torch.manual_seed(seed)
    
    # PyTorch GPU
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # For multi-GPU setups
    
    # Make PyTorch operations deterministic (may reduce performance)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # For reproducible DataLoader workers
    def worker_init_fn(worker_id):
        worker_seed = seed + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)
    
    return worker_init_fn

# Dataset class with robust error handling
class ICHDataset(Dataset):
    def __init__(self, root_dir, class_dirs=None, transform=None):
        """
        Initialize the dataset from a folder structure
        Args:
            root_dir: Root directory (train, val, or test folder)
            class_dirs: List of class directories (defaults to ['ICH', 'normal'])
            transform: Image transformations
        """
        self.transform = transform
        self.image_paths = []
        self.labels = []
        
        if class_dirs is None:
            class_dirs = ['ICH', 'normal']
        
        # Map class names to numeric labels
        self.class_to_label = {
            'ICH': 1,
            'normal': 0
        }
        
        # Collect all image paths and labels
        for class_dir in class_dirs:
            class_path = os.path.join(root_dir, class_dir)
            class_label = self.class_to_label[class_dir]
            
            if not os.path.exists(class_path):
                print(f"Warning: Class directory {class_path} not found")
                continue
                
            files = [f for f in os.listdir(class_path) if f.endswith('.png')]
            print(f"Found {len(files)} images in {class_path}")
            
            for filename in files:
                img_path = os.path.join(class_path, filename)
                self.image_paths.append(img_path)
                self.labels.append(class_label)
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        try:
            img_path = self.image_paths[idx]
            image = Image.open(img_path).convert('L')  # Load as grayscale
            label = self.labels[idx]
            
            if self.transform:
                image = self.transform(image)
                
            return image, label
        except Exception as e:
            print(f"Error loading image {img_path}: {str(e)}")
            # Return a different index to avoid crashes
            return self.__getitem__((idx + 1) % len(self))

# Define a custom ResNet34 model with dropout in each layer
class CustomResNet34WithDropout(nn.Module):
    def __init__(self, seed=None, dropout_prob=0.2):
        super(CustomResNet34WithDropout, self).__init__()
        
        # Set seed specifically for this model's weight initialization
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
        
        self.dropout_prob = dropout_prob
        
        # Load original ResNet34
        self.model = models.resnet34(weights=None)
        
        # Modify first conv for grayscale
        self.model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # Add dropout to each BasicBlock
        self._add_dropout_to_blocks(self.model.layer1, dropout_prob)
        self._add_dropout_to_blocks(self.model.layer2, dropout_prob)
        self._add_dropout_to_blocks(self.model.layer3, dropout_prob)
        self._add_dropout_to_blocks(self.model.layer4, dropout_prob)
        
        # Add dropout after initial conv block
        self.dropout_init = nn.Dropout2d(p=dropout_prob)
        
        # Replace FC layer with dropout + binary classification
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(p=dropout_prob),
            nn.Linear(num_features, 1)
        )
        
        # Apply custom weight initialization
        self._initialize_weights()
    
    def _add_dropout_to_blocks(self, layer, dropout_prob):
        """Add dropout to each BasicBlock in a layer"""
        for block in layer:
            # Add dropout layers as attributes
            block.dropout1 = nn.Dropout2d(p=dropout_prob)
            block.dropout2 = nn.Dropout2d(p=dropout_prob)
            
            # Create new forward function with dropout
            def forward_with_dropout(self, x):
                identity = x
                
                out = self.conv1(x)
                out = self.bn1(out)
                out = self.relu(out)
                out = self.dropout1(out)  # Dropout after first conv block
                
                out = self.conv2(out)
                out = self.bn2(out)
                out = self.dropout2(out)  # Dropout after second conv block
                
                if self.downsample is not None:
                    identity = self.downsample(x)
                
                out += identity
                out = self.relu(out)
                
                return out
            
            # Bind the new forward method
            block.forward = types.MethodType(forward_with_dropout, block)
    
    def _initialize_weights(self):
        """Initialize model weights using He initialization"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Initial convolution block with dropout
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.dropout_init(x)  # Dropout after initial conv
        x = self.model.maxpool(x)
        
        # Residual layers (with dropout inside)
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)
        
        # Final pooling and classification
        x = self.model.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.model.fc(x)
        
        return x

def calculate_kl_divergence_direct(outputs1, outputs2, eps=1e-8):
    """
    Direct KL divergence calculation for binary classification
    Most numerically stable and interpretable approach
    
    Args:
        outputs1: Raw logits from first forward pass [batch_size, 1]
        outputs2: Raw logits from second forward pass [batch_size, 1]
        eps: Small epsilon for numerical stability
    
    Returns:
        kl_loss: Symmetric KL divergence loss (scalar)
    """
    # Convert logits to probabilities using sigmoid
    # For binary classification: P(y=1|x) = sigmoid(logit)
    p1_pos = torch.sigmoid(outputs1.squeeze(-1))  # P(y=1) for model 1, shape: [batch_size]
    p2_pos = torch.sigmoid(outputs2.squeeze(-1))  # P(y=1) for model 2, shape: [batch_size]
    
    # Calculate complementary probabilities P(y=0)
    p1_neg = 1.0 - p1_pos  # P(y=0) for model 1
    p2_neg = 1.0 - p2_pos  # P(y=0) for model 2
    
    # Clamp probabilities to avoid log(0) and ensure numerical stability
    p1_pos = torch.clamp(p1_pos, eps, 1.0 - eps)
    p1_neg = torch.clamp(p1_neg, eps, 1.0 - eps)
    p2_pos = torch.clamp(p2_pos, eps, 1.0 - eps)
    p2_neg = torch.clamp(p2_neg, eps, 1.0 - eps)
    
    # Calculate KL divergence KL(P1||P2) = sum_i P1(i) * log(P1(i) / P2(i))
    # For binary classification, this becomes:
    # KL(P1||P2) = P1(y=0)*log(P1(y=0)/P2(y=0)) + P1(y=1)*log(P1(y=1)/P2(y=1))
    
    kl_div_1_to_2 = p1_neg * torch.log(p1_neg / p2_neg) + p1_pos * torch.log(p1_pos / p2_pos)
    kl_div_2_to_1 = p2_neg * torch.log(p2_neg / p1_neg) + p2_pos * torch.log(p2_pos / p1_pos)
    
    # Take mean over batch dimension
    kl_div_1_to_2 = kl_div_1_to_2.mean()
    kl_div_2_to_1 = kl_div_2_to_1.mean()
    
    # Symmetric KL divergence: 0.5 * (KL(P1||P2) + KL(P2||P1))
    symmetric_kl_loss = 0.5 * (kl_div_1_to_2 + kl_div_2_to_1)
    
    return symmetric_kl_loss

def train_model_with_rdrop(model, train_loader, val_loader, num_epochs=100, learning_rate=0.0001, 
                                alpha=1.0, checkpoint_dir="/home/sai/Desktop/ICH_data/balanced/checkpoints_rdrop_0.3", 
                                seed=42):
    """
    Train model with R-Drop regularization - FIXED VERSION with stable KL divergence
    
    Args:
        model: The model to train (should have dropout layers)
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        num_epochs: Number of training epochs
        learning_rate: Learning rate for optimizer
        alpha: R-Drop regularization strength (weight for KL loss)
        checkpoint_dir: Directory to save checkpoints
        seed: Random seed for reproducibility
    """
    print("Train model with R-Drop function called (STABLE KL VERSION)")
    print(f"R-Drop alpha parameter: {alpha}")
    
    # Set seed again for training reproducibility
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
    
    # Use single GPU setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} for training (single GPU mode)")
    model = model.to(device)
    
    # Create checkpoint directory
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Initialize loss and optimizer
    criterion = nn.BCEWithLogitsLoss()  # For binary classification
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Initialize training tracking variables
    start_time = time.time()
    best_val_loss = float('inf')
    best_epoch = 0
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    train_ce_losses = []  # Track CE loss separately
    train_kl_losses = []  # Track KL loss separately
    
    # Statistics for KL loss monitoring
    kl_nan_count = 0
    total_batches = 0
    
    # Main training loop
    print(f"Starting training for {num_epochs} epochs with R-Drop (STABLE KL)")
    for epoch in range(num_epochs):
        epoch_start = time.time()
        
        # Training phase with R-Drop
        model.train()
        running_loss = 0.0
        running_ce_loss = 0.0
        running_kl_loss = 0.0
        correct = 0
        total = 0
        epoch_kl_nan_count = 0
        
        # Use tqdm for progress tracking
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]")
        for batch_idx, (inputs, labels) in enumerate(train_pbar):
            total_batches += 1
            
            # Move original batch to device
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.float().to(device, non_blocking=True)
            
            # R-Drop Step 1: Duplicate and concatenate inputs
            batch_size = inputs.size(0)
            inputs_repeated = torch.cat([inputs, inputs], dim=0)  # [2*batch_size, 1, H, W]
            labels_repeated = torch.cat([labels, labels], dim=0).view(-1, 1)  # [2*batch_size, 1]
            
            # Zero the parameter gradients
            optimizer.zero_grad()
            
            # R-Drop Step 2: Single forward pass with dropout enabled
            outputs = model(inputs_repeated)  # [2*batch_size, 1]
            
            # R-Drop Step 3: Split the outputs back
            outputs1 = outputs[:batch_size]    # First half: P1w(y|x)
            outputs2 = outputs[batch_size:]    # Second half: P2w(y|x)
            
            # R-Drop Step 4: Calculate classification loss (BCE for binary classification)
            labels = labels.view(-1, 1)
            ce_loss1 = criterion(outputs1, labels)
            ce_loss2 = criterion(outputs2, labels)
            ce_loss = 0.5 * (ce_loss1 + ce_loss2)
            
            # R-Drop Step 5: Calculate KL-divergence loss - FIXED STABLE VERSION
            try:
                kl_loss = calculate_kl_divergence_direct(outputs1, outputs2, eps=1e-8)
                
                # Additional check for numerical issues
                if torch.isnan(kl_loss) or torch.isinf(kl_loss) or kl_loss < 0:
                    print(f"Warning: Invalid KL loss detected at epoch {epoch+1}, batch {batch_idx}, using only CE loss")
                    kl_loss = torch.tensor(0.0, device=outputs1.device)
                    epoch_kl_nan_count += 1
                    kl_nan_count += 1
                    
            except Exception as e:
                print(f"Error in KL calculation at epoch {epoch+1}, batch {batch_idx}: {str(e)}")
                kl_loss = torch.tensor(0.0, device=outputs1.device)
                epoch_kl_nan_count += 1
                kl_nan_count += 1
            
            # R-Drop Step 6: Combine losses
            total_loss = ce_loss + alpha * kl_loss
            
            # Final check for total loss
            if torch.isnan(total_loss) or torch.isinf(total_loss):
                print(f"Warning: NaN/Inf detected in total loss at epoch {epoch+1}, batch {batch_idx}, skipping batch")
                continue
            
            # R-Drop Step 7: Backward and optimize
            total_loss.backward()
            # Add gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            # Statistics (using average of both outputs for accuracy)
            running_loss += total_loss.item() * batch_size
            running_ce_loss += ce_loss.item() * batch_size
            running_kl_loss += kl_loss.item() * batch_size
            
            with torch.no_grad():
                # Use average prediction from both outputs
                probs1_binary = torch.sigmoid(outputs1)
                probs2_binary = torch.sigmoid(outputs2)
                avg_probs = 0.5 * (probs1_binary + probs2_binary)
                predicted = (avg_probs >= 0.5).float()
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            
            # Update progress bar with additional KL info
            batch_acc = (predicted == labels).sum().item() / labels.size(0)
            train_pbar.set_postfix({
                'loss': f"{total_loss.item():.4f}",
                'ce': f"{ce_loss.item():.4f}",
                'kl': f"{kl_loss.item():.4f}",
                'acc': f"{batch_acc:.4f}",
                'kl_fails': epoch_kl_nan_count
            })
            
            # Clean up memory
            del inputs, labels, inputs_repeated, labels_repeated
        
        # Print KL loss statistics for this epoch
        if epoch_kl_nan_count > 0:
            print(f"\nEpoch {epoch+1}: {epoch_kl_nan_count} batches had KL issues out of {len(train_loader)} total batches")
        
        epoch_train_loss = running_loss / len(train_loader.dataset)
        epoch_train_ce_loss = running_ce_loss / len(train_loader.dataset)
        epoch_train_kl_loss = running_kl_loss / len(train_loader.dataset)
        epoch_train_acc = correct / total
        
        train_losses.append(epoch_train_loss)
        train_ce_losses.append(epoch_train_ce_loss)
        train_kl_losses.append(epoch_train_kl_loss)
        train_accs.append(epoch_train_acc)
        
        # Validation phase (no R-Drop, just standard evaluation)
        model.eval()
        running_val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Valid]")
            for inputs, labels in val_pbar:
                inputs = inputs.to(device, non_blocking=True)
                labels = labels.float().to(device, non_blocking=True).view(-1, 1)
                
                # Standard forward pass (no R-Drop during validation)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                running_val_loss += loss.item() * inputs.size(0)
                predicted = (torch.sigmoid(outputs) >= 0.5).float()
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()
                
                # Update progress bar
                batch_val_acc = (predicted == labels).sum().item() / labels.size(0)
                val_pbar.set_postfix({
                    'loss': f"{loss.item():.4f}",
                    'acc': f"{batch_val_acc:.4f}"
                })
                del inputs, labels
        
        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        epoch_val_acc = val_correct / val_total
        val_losses.append(epoch_val_loss)
        val_accs.append(epoch_val_acc)
        gc.collect()
        
        # Print epoch results with KL statistics
        epoch_time = time.time() - epoch_start
        print(f"\nEpoch {epoch+1}/{num_epochs} completed in {epoch_time:.1f}s")
        print(f"Train Loss: {epoch_train_loss:.4f} (CE: {epoch_train_ce_loss:.4f}, KL: {epoch_train_kl_loss:.4f}), Train Acc: {epoch_train_acc:.4f}")
        print(f"Val Loss: {epoch_val_loss:.4f}, Val Acc: {epoch_val_acc:.4f}")
        if epoch_kl_nan_count > 0:
            print(f"KL Issues: {epoch_kl_nan_count}/{len(train_loader)} batches")
        
        # Save checkpoint for every epoch
        checkpoint_path = os.path.join(checkpoint_dir, f"rdrop_epoch_{epoch+1}.pth")
        
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': epoch_val_loss,
            'alpha': alpha,
            'seed': seed,
            'train_loss': epoch_train_loss,
            'train_ce_loss': epoch_train_ce_loss,
            'train_kl_loss': epoch_train_kl_loss,
            'kl_nan_count': kl_nan_count,
            'total_batches': total_batches,
        }, checkpoint_path)
        
        # Save best model
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_epoch = epoch + 1
            best_model_path = os.path.join(checkpoint_dir, "rdrop_best_model.pth")
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': best_epoch,
                'val_loss': best_val_loss,
                'alpha': alpha,
                'seed': seed,
                'kl_nan_count': kl_nan_count,
                'total_batches': total_batches,
            }, best_model_path)
            print(f"→ New best model saved with validation loss: {best_val_loss:.4f}")
    
    # Training completed
    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time/60:.1f} minutes")
    print(f"Best model at epoch {best_epoch} with validation loss: {best_val_loss:.4f}")
    
    # Print final KL statistics
    kl_success_rate = ((total_batches - kl_nan_count) / total_batches) * 100 if total_batches > 0 else 0
    print(f"KL Calculation Success Rate: {kl_success_rate:.2f}% ({total_batches - kl_nan_count}/{total_batches})")
    
    # Load the best model
    best_model = CustomResNet34WithDropout(seed=seed, dropout_prob=model.dropout_prob)
    checkpoint = torch.load(os.path.join(checkpoint_dir, "rdrop_best_model.pth"))
    best_model.load_state_dict(checkpoint['model_state_dict'])
    best_model = best_model.to(device)
    
    return best_model, {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accs': train_accs,
        'val_accs': val_accs,
        'train_ce_losses': train_ce_losses,
        'train_kl_losses': train_kl_losses,
        'best_epoch': best_epoch,
        'best_val_loss': best_val_loss,
        'alpha': alpha,
        'kl_nan_count': kl_nan_count,
        'total_batches': total_batches,
        'kl_success_rate': kl_success_rate
    }

# Evaluate the model on the test set
def evaluate_model(model, test_loader):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    
    print("Evaluating model on test set...")
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        test_pbar = tqdm(test_loader, desc="Testing")
        for inputs, labels in test_pbar:
            inputs = inputs.to(device, non_blocking=True)
            
            # Forward pass
            outputs = model(inputs)
            
            probs = torch.sigmoid(outputs).cpu().numpy().flatten()
            preds = (probs >= 0.5).astype(int)
            
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    
    # Calculate metrics
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    accuracy = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds)
    recall = recall_score(all_labels, all_preds)  # Sensitivity
    f1 = f1_score(all_labels, all_preds)
    try:
        roc_auc = roc_auc_score(all_labels, all_probs)
    except:
        roc_auc = 0.0
    cm = confusion_matrix(all_labels, all_preds)
    
    # Calculate sensitivity and specificity
    if len(cm) == 2:  # Make sure confusion matrix has correct shape
        tn, fp, fn, tp = cm.ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    else:
        sensitivity = recall
        specificity = 0.0
    
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall/Sensitivity: {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"Confusion Matrix:")
    print(cm)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc,
        'confusion_matrix': cm,
        'sensitivity': sensitivity,
        'specificity': specificity
    }

# Save misclassified images
def save_misclassified_images(model, test_loader, output_dir):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    
    # Create output directories
    fp_dir = os.path.join(output_dir, "false_positives")
    fn_dir = os.path.join(output_dir, "false_negatives")
    os.makedirs(fp_dir, exist_ok=True)
    os.makedirs(fn_dir, exist_ok=True)
    
    # Track misclassified images
    fp_count = 0
    fn_count = 0
    
    with torch.no_grad():
        for batch_idx, (inputs, labels) in enumerate(tqdm(test_loader, desc="Finding misclassified images")):
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.cpu().numpy()
            
            # Forward pass
            outputs = model(inputs)
            
            probs = torch.sigmoid(outputs).cpu().numpy().flatten()
            preds = (probs >= 0.5).astype(int)
            
            # Get batch indices where predictions don't match labels
            misclassified_indices = np.where(preds != labels)[0]
            
            # Process each misclassified image in this batch
            for idx in misclassified_indices:
                # Calculate the global index
                global_idx = batch_idx * test_loader.batch_size + idx
                if global_idx >= len(test_loader.dataset):
                    continue
                    
                img_path = test_loader.dataset.image_paths[global_idx]
                true_label = labels[idx]
                pred_label = preds[idx]
                prob = probs[idx]
                
                # Create a meaningful filename with prediction probability
                filename = os.path.basename(img_path)
                new_filename = f"prob_{prob:.4f}_{filename}"
                
                # Copy to appropriate folder
                if true_label == 0 and pred_label == 1:  # False positive
                    shutil.copy(img_path, os.path.join(fp_dir, new_filename))
                    fp_count += 1
                elif true_label == 1 and pred_label == 0:  # False negative
                    shutil.copy(img_path, os.path.join(fn_dir, new_filename))
                    fn_count += 1
    
    print(f"Saved {fp_count} false positive images to {fp_dir}")
    print(f"Saved {fn_count} false negative images to {fn_dir}")
    
    return fp_dir, fn_dir

def plot_training_history_rdrop(history, save_dir):
    """
    Plot training and validation loss and accuracy curves for R-Drop training
    """
    # Extract data from history
    train_losses = history['train_losses']
    val_losses = history['val_losses']
    train_accs = history['train_accs']
    val_accs = history['val_accs']
    train_ce_losses = history['train_ce_losses']
    train_kl_losses = history['train_kl_losses']
    epochs = range(1, len(train_losses) + 1)
    
    # Set up the plotting style
    plt.style.use('default')
    plt.rcParams['figure.figsize'] = (20, 12)
    plt.rcParams['font.size'] = 12
    
    # Create a 2x3 subplot layout
    fig, ((ax1, ax2, ax3), (ax4, ax5, ax6)) = plt.subplots(2, 3, figsize=(20, 12))
    fig.suptitle('R-Drop Training History', fontsize=16, fontweight='bold')
    
    # Plot 1: Total Loss
    ax1.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2, marker='o', markersize=4)
    ax1.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2, marker='s', markersize=4)
    ax1.set_title('Total Loss (CE + α×KL)', fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(1, len(epochs))
    
    # Plot 2: CE Loss
    ax2.plot(epochs, train_ce_losses, 'g-', label='Training CE Loss', linewidth=2, marker='o', markersize=4)
    ax2.set_title('Cross-Entropy Loss', fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('CE Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(1, len(epochs))
    
    # Plot 3: KL Loss
    ax3.plot(epochs, train_kl_losses, 'm-', label='Training KL Loss', linewidth=2, marker='o', markersize=4)
    ax3.set_title('KL Divergence Loss', fontweight='bold')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('KL Loss')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(1, len(epochs))
    
    # Plot 4: Accuracy
    ax4.plot(epochs, [acc * 100 for acc in train_accs], 'b-', label='Training Accuracy', linewidth=2, marker='o', markersize=4)
    ax4.plot(epochs, [acc * 100 for acc in val_accs], 'r-', label='Validation Accuracy', linewidth=2, marker='s', markersize=4)
    ax4.set_title('Model Accuracy', fontweight='bold')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('Accuracy (%)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.set_xlim(1, len(epochs))
    ax4.set_ylim(0, 100)
    
    # Plot 5: Loss Components Comparison
    ax5.plot(epochs, train_ce_losses, 'g-', label='CE Loss', linewidth=2, marker='o', markersize=4)
    ax5.plot(epochs, [kl * history['alpha'] for kl in train_kl_losses], 'c-', label=f'α×KL Loss (α={history["alpha"]})', linewidth=2, marker='s', markersize=4)
    ax5.set_title('Loss Components Comparison', fontweight='bold')
    ax5.set_xlabel('Epoch')
    ax5.set_ylabel('Loss')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    ax5.set_xlim(1, len(epochs))
    
    # Plot 6: Overfitting Analysis
    acc_gap = [abs(train_acc - val_acc) * 100 for train_acc, val_acc in zip(train_accs, val_accs)]
    ax6.plot(epochs, acc_gap, 'orange', label='Train-Val Accuracy Gap', linewidth=2, marker='d', markersize=4)
    ax6.set_title('Overfitting Analysis', fontweight='bold')
    ax6.set_xlabel('Epoch')
    ax6.set_ylabel('Accuracy Gap (%)')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    ax6.set_xlim(1, len(epochs))
    ax6.axhline(y=5, color='red', linestyle='--', alpha=0.7, label='5% Gap Threshold')
    ax6.legend()
    
    # Add text box with best epoch info
    best_epoch = history['best_epoch']
    best_val_loss = history['best_val_loss']
    textstr = f'Best Model:\nEpoch: {best_epoch}\nVal Loss: {best_val_loss:.4f}\nα: {history["alpha"]}'
    props = dict(boxstyle='round', facecolor='lightblue', alpha=0.7)
    ax1.text(0.05, 0.95, textstr, transform=ax1.transAxes, fontsize=10,
             verticalalignment='top', bbox=props)
    
    # Adjust layout to prevent overlapping
    plt.tight_layout()
    
    # Save the plot
    plot_path = os.path.join(save_dir, 'training_history_rdrop_0.3.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Training plots saved to: {plot_path}")
    
    plt.close()

def main(seed=42):
    print("Main function started", flush=True)
    
    # Set seed for complete reproducibility
    worker_init_fn = set_seed(seed)
    
    # Enable multiprocessing for DataLoader
    try:
        mp.set_start_method('spawn', force=True)
    except RuntimeError:
        pass  # Method already set
    
    # Define directories
    base_dir = "/home/sai/Desktop/ICH_data/balanced"
    train_dir = os.path.join(base_dir, "train")
    val_dir = os.path.join(base_dir, "val")
    test_dir = os.path.join(base_dir, "test")
    
    checkpoint_dir = os.path.join(base_dir, "checkpoints_balanced_rdrop_0.3")
    model_save_path = os.path.join(base_dir, "ich_grayscale_resnet34_balanced_rdrop_0.3.pth")
    misclassified_dir = os.path.join(base_dir, "misclassified_rdrop_0.3")
    
    print("Directories defined", flush=True)
    
    # Check if directories exist
    for dir_name, dir_path in [("train", train_dir), ("val", val_dir), ("test", test_dir)]:
        if not os.path.exists(dir_path):
            print(f"Error: {dir_name} directory {dir_path} does not exist!")
            print("Please run the dataset balancing script first.")
            return
        else:
            print(f"Found {dir_name} directory: {dir_path}")
    
    # Create necessary directories
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(misclassified_dir, exist_ok=True)
    
    print("Directories created", flush=True)
    
    # Define transformations for grayscale images
    train_transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.456], std=[0.224])
    ])
    
    val_test_transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.456], std=[0.224])
    ])
    
    print("Transformations defined", flush=True)
    
    # Create datasets directly from folders
    print("Creating train dataset...", flush=True)
    train_dataset = ICHDataset(train_dir, transform=train_transform)
    print("Creating validation dataset...", flush=True)
    val_dataset = ICHDataset(val_dir, transform=val_test_transform)
    print("Creating test dataset...", flush=True)
    test_dataset = ICHDataset(test_dir, transform=val_test_transform)
    
    print("Datasets created", flush=True)
    
    # Create data loaders with seeded workers
    batch_size = 8  # You might need to reduce this due to R-Drop doubling effective batch size
    
    print(f"Creating data loaders with batch size {batch_size}...", flush=True)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                             num_workers=0, worker_init_fn=worker_init_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                           num_workers=0, worker_init_fn=worker_init_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, 
                            num_workers=0, worker_init_fn=worker_init_fn)
    
    print(f"Training samples: {len(train_dataset)}", flush=True)
    print(f"Validation samples: {len(val_dataset)}", flush=True)
    print(f"Testing samples: {len(test_dataset)}", flush=True)
    
    # Check for class balance (should be balanced now)
    train_labels = train_dataset.labels
    ich_count = sum(train_labels)
    normal_count = len(train_labels) - ich_count
    print(f"Training set class distribution - ICH: {ich_count}, Normal: {normal_count}", flush=True)
    
    # Build model with dropout and seeded weight initialization
    print("Building model with dropout and seeded initialization...", flush=True)
    model = CustomResNet34WithDropout(seed=seed, dropout_prob=0.3)
    print(f"Model built successfully with seed {seed} and dropout probability 0.3", flush=True)
    
    # Print model summary
    print("Model architecture:")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Count dropout layers
    dropout_count = sum(1 for m in model.modules() if isinstance(m, (nn.Dropout, nn.Dropout2d)))
    print(f"Total dropout layers: {dropout_count}")
    
    # Train model with R-Drop
    print("Starting training with R-Drop...", flush=True)
    trained_model, training_history = train_model_with_rdrop(
        model, train_loader, val_loader, 
        num_epochs=25,  # Adjust as needed
        learning_rate=0.001,
        alpha=5,  # R-Drop regularization strength
        checkpoint_dir=checkpoint_dir,
        seed=seed
    )
    
    # Save the final model with seed information
    torch.save({
        'model_state_dict': trained_model.state_dict(),
        'model_architecture': 'CustomResNet34WithDropout',
        'dropout_prob': 0.3,
        'seed': seed,
        'training_history': training_history,
        'rdrop_alpha': training_history['alpha'],
        'timestamp': datetime.now().isoformat(),
    }, model_save_path)
    print(f"Final model saved to {model_save_path}")
    
    # Evaluate model
    print("Evaluating model...")
    metrics = evaluate_model(trained_model, test_loader)
    
    # Save evaluation results
    results_path = os.path.join(base_dir, "evaluation_results_rdrop_0.1.txt")
    with open(results_path, 'w') as f:
        f.write(f"ICH Classification Model Evaluation Results (R-Drop)\n")
        f.write(f"{'='*50}\n")
        f.write(f"Timestamp: {datetime.now().isoformat()}\n")
        f.write(f"Seed used: {seed}\n")
        f.write(f"Model: CustomResNet34WithDropout\n")
        f.write(f"Dropout probability: 0.3\n")
        f.write(f"R-Drop alpha: {training_history['alpha']}\n")
        f.write(f"Training epochs: {training_history['best_epoch']}\n")
        f.write(f"Best validation loss: {training_history['best_val_loss']:.4f}\n\n")
        
        f.write("Test Set Performance:\n")
        f.write(f"Accuracy: {metrics['accuracy']:.4f}\n")
        f.write(f"Precision: {metrics['precision']:.4f}\n")
        f.write(f"Recall/Sensitivity: {metrics['sensitivity']:.4f}\n")
        f.write(f"Specificity: {metrics['specificity']:.4f}\n")
        f.write(f"F1 Score: {metrics['f1']:.4f}\n")
        f.write(f"ROC AUC: {metrics['roc_auc']:.4f}\n\n")
        
        f.write("Confusion Matrix:\n")
        f.write(f"{metrics['confusion_matrix']}\n")
    
    print(f"Evaluation results saved to {results_path}")
    
    # Save misclassified images
    print("Saving misclassified images...")
    fp_dir, fn_dir = save_misclassified_images(trained_model, test_loader, misclassified_dir)
    
    # Plot training history
    print("Creating training plots...")
    plot_training_history_rdrop(training_history, base_dir)
    
    # Print summary
    print("\n" + "="*60)
    print("TRAINING COMPLETE - SUMMARY (R-DROP)")
    print("="*60)
    print(f"Seed used: {seed}")
    print(f"Dropout probability: 0.3")
    print(f"R-Drop alpha: {training_history['alpha']}")
    print(f"Best epoch: {training_history['best_epoch']}")
    print(f"Best validation loss: {training_history['best_val_loss']:.4f}")
    print(f"Test accuracy: {metrics['accuracy']:.4f}")
    print(f"Test F1 score: {metrics['f1']:.4f}")
    print(f"Test ROC AUC: {metrics['roc_auc']:.4f}")
    print(f"Model saved to: {model_save_path}")
    print(f"Results saved to: {results_path}")
    print("="*60)
    
    print("All done! R-Drop training completed successfully.", flush=True)
    return trained_model, metrics, training_history

if __name__ == "__main__":
    try:
        print("Script execution started", flush=True)
        
        # You can change the seed here for different runs
        SEED = 42  # Change this to get different but reproducible results
        
        print(f"Starting R-Drop training with seed: {SEED}")
        model, metrics, history = main(seed=SEED)
        
        print("Script completed successfully", flush=True)
        
    except Exception as e:
        import traceback
        print(f"ERROR: {str(e)}", flush=True)
        traceback.print_exc()