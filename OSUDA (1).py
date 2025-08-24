import os
import time
import random
from datetime import datetime
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image, ImageFile
import numpy as np
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
import matplotlib.pyplot as plt
import types
import gc

# Allow loading truncated images
ImageFile.LOAD_TRUNCATED_IMAGES = True

def set_seed(seed=42):
    """Set seeds for reproducible results"""
    print(f"Setting random seed to {seed} for reproducibility")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    def worker_init_fn(worker_id):
        worker_seed = seed + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)
        torch.manual_seed(worker_seed)
    
    return worker_init_fn

class ICHDataset(Dataset):
    """Dataset class for ICH images with robust error handling"""
    def __init__(self, root_dir, class_dirs=None, transform=None):
        self.transform = transform
        self.image_paths = []
        self.labels = []
        
        if class_dirs is None:
            class_dirs = ['ICH', 'normal']
        
        self.class_to_label = {'ICH': 1, 'normal': 0}
        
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
            image = Image.open(img_path).convert('L')
            label = self.labels[idx]
            
            if self.transform:
                image = self.transform(image)
                
            return image, label
        except Exception as e:
            print(f"Error loading image {img_path}: {str(e)}")
            return self.__getitem__((idx + 1) % len(self))

class CustomResNet34WithDropout(nn.Module):
    """Custom ResNet34 with dropout layers (your R-Drop model)"""
    def __init__(self, seed=None, dropout_prob=0.2):
        super(CustomResNet34WithDropout, self).__init__()
        
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
        
        self.dropout_prob = dropout_prob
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
        
        self._initialize_weights()
    
    def _add_dropout_to_blocks(self, layer, dropout_prob):
        """Add dropout to each BasicBlock in a layer"""
        for block in layer:
            block.dropout1 = nn.Dropout2d(p=dropout_prob)
            block.dropout2 = nn.Dropout2d(p=dropout_prob)
            
            def forward_with_dropout(self, x):
                identity = x
                
                out = self.conv1(x)
                out = self.bn1(out)
                out = self.relu(out)
                out = self.dropout1(out)
                
                out = self.conv2(out)
                out = self.bn2(out)
                out = self.dropout2(out)
                
                if self.downsample is not None:
                    identity = self.downsample(x)
                
                out += identity
                out = self.relu(out)
                
                return out
            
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
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.dropout_init(x)
        x = self.model.maxpool(x)
        
        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        x = self.model.layer4(x)
        
        x = self.model.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.model.fc(x)
        
        return x

class OSUDAAdapter:
    """
    Off-the-Shelf Unsupervised Domain Adaptation (OSUDA) implementation
    Optimized for your R-Drop trained model
    """
    def __init__(self, model, eta0=0.1, lambda_se=10.0, device='cuda'):
        """
        Initialize OSUDA adapter
        
        Args:
            model: Pre-trained R-Drop model with BatchNorm layers
            eta0: Initial momentum parameter for exponential decay
            lambda_se: Weight for self-entropy minimization loss
            device: Device to run on
        """
        self.model = model.to(device)
        self.device = device
        self.eta0 = eta0
        self.lambda_se = lambda_se
        
        # Store original BN statistics from source domain
        self.store_source_bn_stats()
        
    def store_source_bn_stats(self):
        """Store source domain BN statistics from R-Drop model"""
        self.source_bn_stats = {}
        
        print("Storing source domain BatchNorm statistics from R-Drop model...")
        
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                print(f"  Storing BN stats for layer: {name}")
                
                self.source_bn_stats[name] = {
                    'running_mean': module.running_mean.clone(),
                    'running_var': module.running_var.clone(),
                    'weight': module.weight.clone() if module.weight is not None else None,
                    'bias': module.bias.clone() if module.bias is not None else None
                }
                
                print(f"    Mean of running_mean: {module.running_mean.mean().item():.4f}")
                print(f"    Mean of running_var: {module.running_var.mean().item():.4f}")
        
        print(f"Stored BatchNorm statistics for {len(self.source_bn_stats)} layers")
        
        if len(self.source_bn_stats) == 0:
            raise ValueError("No BatchNorm layers found! OSUDA requires BatchNorm layers.")
    
    def calculate_channel_transferability(self, current_stats, source_stats, eps=1e-5):
        # Move source stats to device
        device = current_stats['running_mean'].device
        source_mean = source_stats['running_mean'].to(device)
        source_var = source_stats['running_var'].to(device)
        
        # Normalize statistics (Eq. 5)
        source_norm = source_mean / (torch.sqrt(source_var + eps))
        current_norm = current_stats['running_mean'] / (torch.sqrt(current_stats['running_var'] + eps))
        
        # Channel-wise distance
        d_lc = torch.abs(source_norm - current_norm)
        s_lc = 1 / (1 + d_lc)  # Transferability measure
        
        # Normalize across all channels/layers
        total_s_lc = torch.sum(s_lc)
        alpha_lc = (s_lc / total_s_lc) * len(s_lc)  # Scale by channel count
        return 1 + alpha_lc  # Weight for HBS loss
        
    def calculate_hbs_loss(self, iteration):
        """Calculate High-order Batch Statistics (HBS) consistency loss (Eq. 4)"""
        hbs_loss = 0.0
        total_modules = 0
        
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)) and name in self.source_bn_stats:
                source_stats = self.source_bn_stats[name]
                
                # Current target domain BN parameters
                current_weight = module.weight if module.weight is not None else torch.zeros_like(source_stats['weight'])
                current_bias = module.bias if module.bias is not None else torch.zeros_like(source_stats['bias'])
                
                # Source domain BN parameters
                source_weight = source_stats['weight'] if source_stats['weight'] is not None else torch.zeros_like(current_weight)
                source_bias = source_stats['bias'] if source_stats['bias'] is not None else torch.zeros_like(current_bias)
                
                # Calculate current running statistics for transferability
                current_stats = {
                    'running_mean': module.running_mean,
                    'running_var': module.running_var
                }
                
                # Calculate adaptive channel weights
                weight = self.calculate_channel_transferability(current_stats, source_stats)
                
                # HBS loss: weighted L1 distance between high-order statistics
                weight_loss = torch.sum(weight * torch.abs(source_weight - current_weight))
                bias_loss = torch.sum(weight * torch.abs(source_bias - current_bias))
                if iteration==0:
                    print("S_W,c_w,S_B,c_B",source_weight,current_weight, source_bias, current_bias)
                hbs_loss += (weight_loss + bias_loss)
                if iteration==0:
                    print("HBS loss", hbs_loss)
                total_modules += 1
        
        return hbs_loss / total_modules if total_modules > 0 else torch.tensor(0.0, device=self.device)
    
    def calculate_self_entropy_loss(self, outputs):
        """Calculate self-entropy minimization loss (Eq. 6) for binary classification"""
        # Convert logits to probabilities for binary classification
        probs = torch.sigmoid(outputs.squeeze(-1))  # P(y=1)
        probs_binary = torch.stack([1 - probs, probs], dim=1)  # [P(y=0), P(y=1)]
        
        # Calculate entropy
        log_probs = torch.log(probs_binary + 1e-8)
        entropy = -torch.sum(probs_binary * log_probs, dim=1)
        
        return entropy.mean()
    
    def update_bn_statistics_with_momentum(self, iteration):
        eta_t = self.eta0 * np.exp(-iteration / 10000.0)
        eta_t = max(eta_t, 0.0001)
    
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)) and name in self.source_bn_stats:
                # Get current BATCH statistics (not running stats!)
                # current_mean = module.mean.data.clone()
                # current_var = module.var.data.clone()
                
                # Get stored SOURCE statistics
                source_stats = self.source_bn_stats[name]
                # source_mean = source_stats['running_mean'].to(current_mean.device)
                # source_var = source_stats['running_var'].to(current_var.device)
                
                # Update running statistics (Eq. 3)
                # module.running_mean.data = (1 - eta_t) * module.running_mean.data + eta_t * source_mean
                # module.running_var.data = (1 - eta_t) * module.running_var.data + eta_t * source_var
                #                 # Update running mean and variance with momentum (Eq. 3)
                module.running_mean.data = (1 - eta_t) * module.running_mean.data + eta_t * source_stats['running_mean']
                module.running_var.data = (1 - eta_t) * module.running_var.data + eta_t * source_stats['running_var']


                
    def adapt_to_target(self, target_loader, num_epochs=15, learning_rate=1e-4, 
                       save_dir=None, verbose=True):
        """Adapt the R-Drop model to target domain using OSUDA"""
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        
        # Set model to training mode for BN adaptation
        self.model.train()
        
        # Only optimize BN parameters (preserves R-Drop learned features)
        bn_params = []
        total_bn_params = 0
        
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                if module.weight is not None:
                    bn_params.append(module.weight)
                    total_bn_params += module.weight.numel()
                if module.bias is not None:
                    bn_params.append(module.bias)
                    total_bn_params += module.bias.numel()
        
        print(f"OSUDA will optimize {total_bn_params:,} BatchNorm parameters")
        print(f"Preserving {sum(p.numel() for p in self.model.parameters()) - total_bn_params:,} R-Drop learned parameters")
        
        optimizer = optim.Adam(bn_params, lr=learning_rate)
        
        # Training history
        history = {
            'hbs_losses': [],
            'se_losses': [],
            'total_losses': [],
            'iterations': [],
            'eta_values': []
        }
        
        iteration = 0
        start_time = time.time()
        
        if verbose:
            print(f"Starting OSUDA adaptation for {num_epochs} epochs")
            print(f"Target dataset size: {len(target_loader.dataset)}")
            print(f"Learning rate: {learning_rate}")
            print(f"Initial eta0: {self.eta0}")
            print(f"Lambda SE: {self.lambda_se}")
        
        for epoch in range(num_epochs):
            epoch_hbs_loss = 0.0
            epoch_se_loss = 0.0
            epoch_total_loss = 0.0
            
            # Linear decay of lambda for SE loss
            current_lambda = self.lambda_se * np.exp(-epoch / (num_epochs * 0.5))
            
            pbar = tqdm(target_loader, desc=f"Epoch {epoch+1}/{num_epochs}") if verbose else target_loader
            
            for batch_idx, (inputs, _) in enumerate(pbar):  # Labels not used in OSUDA
                inputs = inputs.to(self.device)
                
                # Update BN statistics with momentum (Eq. 3)
                self.update_bn_statistics_with_momentum(iteration)
                current_eta = self.eta0 * np.exp(-iteration / 10000.0)
                
                optimizer.zero_grad()
                
                # Forward pass through adapted model
                outputs = self.model(inputs)
                
                # Calculate HBS loss (Eq. 4)
                hbs_loss = self.calculate_hbs_loss(iteration)
                
                # Calculate self-entropy loss (Eq. 6)
                se_loss = self.calculate_self_entropy_loss(outputs)
                
                # Total loss: L = L_HBS + λ * L_SE
                total_loss = hbs_loss + current_lambda * se_loss
                
                # Backward pass - only updates BN parameters
                total_loss.backward()
                optimizer.step()
                
                # Update statistics
                epoch_hbs_loss += hbs_loss.item()
                epoch_se_loss += se_loss.item()
                epoch_total_loss += total_loss.item()
                
                # Update progress bar
                if verbose:
                    pbar.set_postfix({
                        'HBS': f"{hbs_loss.item():.4f}",
                        'SE': f"{se_loss.item():.4f}",
                        'Total': f"{total_loss.item():.4f}",
                        'λ': f"{current_lambda:.2f}",
                        'η': f"{current_eta:.4f}"
                    })
                
                iteration += 1
            
            # Average losses for the epoch
            epoch_hbs_loss /= len(target_loader)
            epoch_se_loss /= len(target_loader)
            epoch_total_loss /= len(target_loader)
            
            # Store history
            history['hbs_losses'].append(epoch_hbs_loss)
            history['se_losses'].append(epoch_se_loss)
            history['total_losses'].append(epoch_total_loss)
            history['iterations'].append(iteration)
            history['eta_values'].append(current_eta)
            
            if verbose:
                print(f"Epoch {epoch+1}/{num_epochs} - "
                      f"HBS Loss: {epoch_hbs_loss:.4f}, "
                      f"SE Loss: {epoch_se_loss:.4f}, "
                      f"Total Loss: {epoch_total_loss:.4f}, "
                      f"η: {current_eta:.4f}")
        
        total_time = time.time() - start_time
        
        if verbose:
            print(f"OSUDA adaptation completed in {total_time/60:.1f} minutes")
        
        # Save adapted model
        if save_dir:
            adapted_model_path = os.path.join(save_dir, "osuda_adapted_rdrop_model.pth")
            torch.save({
                'model_state_dict': self.model.state_dict(),
                'adaptation_history': history,
                'source_bn_stats': self.source_bn_stats,
                'num_epochs': num_epochs,
                'learning_rate': learning_rate,
                'lambda_se': self.lambda_se,
                'eta0': self.eta0,
                'timestamp': datetime.now().isoformat(),
                'model_type': 'R-Drop + OSUDA',
            }, adapted_model_path)
            
            if verbose:
                print(f"OSUDA adapted model saved to: {adapted_model_path}")
        
        return history

def evaluate_model(model, test_loader):
    """Evaluate the model on test set"""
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
    recall = recall_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    try:
        roc_auc = roc_auc_score(all_labels, all_probs)
    except:
        roc_auc = 0.0
    cm = confusion_matrix(all_labels, all_preds)
    
    # Calculate sensitivity and specificity
    if len(cm) == 2:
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

def plot_osuda_history(history, save_dir):
    """Plot OSUDA adaptation history"""
    plt.style.use('default')
    plt.rcParams['figure.figsize'] = (15, 10)
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('OSUDA Adaptation History', fontsize=16, fontweight='bold')
    
    epochs = range(1, len(history['hbs_losses']) + 1)
    
    # Plot 1: Total Loss
    ax1.plot(epochs, history['total_losses'], 'b-', label='Total Loss', linewidth=2, marker='o')
    ax1.set_title('Total Loss (HBS + λ×SE)', fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: HBS Loss
    ax2.plot(epochs, history['hbs_losses'], 'g-', label='HBS Loss', linewidth=2, marker='s')
    ax2.set_title('High-order Batch Statistics Loss', fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('HBS Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: SE Loss
    ax3.plot(epochs, history['se_losses'], 'm-', label='Self-Entropy Loss', linewidth=2, marker='^')
    ax3.set_title('Self-Entropy Minimization Loss', fontweight='bold')
    ax3.set_xlabel('Epoch')
    ax3.set_ylabel('SE Loss')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Eta Values
    ax4.plot(epochs, history['eta_values'], 'r-', label='Momentum η', linewidth=2, marker='d')
    ax4.set_title('Momentum Parameter Decay', fontweight='bold')
    ax4.set_xlabel('Epoch')
    ax4.set_ylabel('η Value')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    plot_path = os.path.join(save_dir, 'osuda_adaptation_history.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"OSUDA plots saved to: {plot_path}")
    plt.close()

# def split_test_data_70_30(test_dir, base_dir, seed=42):
#     """
#     Split test data into 70% (adaptation) and 30% (final testing) while maintaining class balance
#     Creates separate folders for each split
#     """
#     print("="*60)
#     print("SPLITTING TEST DATA INTO 70% ADAPTATION / 30% TESTING")
#     print("="*60)
    
#     # Set seed for reproducible splits
#     random.seed(seed)
#     np.random.seed(seed)
    
#     # Create output directories
#     adaptation_dir = os.path.join(base_dir, "test_adaptation_70")
#     final_test_dir = os.path.join(base_dir, "test_final_30")
    
#     # Create class subdirectories
#     for split_dir in [adaptation_dir, final_test_dir]:
#         os.makedirs(os.path.join(split_dir, "ICH"), exist_ok=True)
#         os.makedirs(os.path.join(split_dir, "normal"), exist_ok=True)
    
#     # Process each class separately to maintain balance
#     total_adaptation = 0
#     total_final_test = 0
    
#     for class_name in ["ICH", "normal"]:
#         class_dir = os.path.join(test_dir, class_name)
        
#         if not os.path.exists(class_dir):
#             print(f"Warning: Class directory {class_dir} not found")
#             continue
        
#         # Get all image files
#         image_files = [f for f in os.listdir(class_dir) if f.endswith('.png')]
#         print(f"Found {len(image_files)} {class_name} images")
        
#         # Shuffle the files
#         random.shuffle(image_files)
        
#         # Split 70-30
#         split_idx = int(0.7 * len(image_files))
#         adaptation_files = image_files[:split_idx]
#         final_test_files = image_files[split_idx:]
        
#         print(f"  {class_name}: {len(adaptation_files)} for adaptation, {len(final_test_files)} for final testing")
        
#         # Copy files to adaptation directory
#         adaptation_class_dir = os.path.join(adaptation_dir, class_name)
#         for filename in adaptation_files:
#             src_path = os.path.join(class_dir, filename)
#             dst_path = os.path.join(adaptation_class_dir, filename)
#             import shutil
#             shutil.copy2(src_path, dst_path)
        
#         # Copy files to final test directory
#         final_test_class_dir = os.path.join(final_test_dir, class_name)
#         for filename in final_test_files:
#             src_path = os.path.join(class_dir, filename)
#             dst_path = os.path.join(final_test_class_dir, filename)
#             shutil.copy2(src_path, dst_path)
        
#         total_adaptation += len(adaptation_files)
#         total_final_test += len(final_test_files)
    
#     print(f"\nSplit completed:")
#     print(f"  Adaptation set (70%): {total_adaptation} images -> {adaptation_dir}")
#     print(f"  Final test set (30%): {total_final_test} images -> {final_test_dir}")
#     print("="*60)
    
#     return adaptation_dir, final_test_dir

def main_osuda_pipeline():
    """
    Complete OSUDA pipeline with 70-30 test split:
    1. Split test data into 70% adaptation / 30% final testing
    2. Load R-Drop model and evaluate on original test set
    3. Apply OSUDA adaptation on 70% of test data
    4. Test adapted model on remaining 30% of test data
    """
    # print("="*60)
    # print("OSUDA ADAPTATION FOR R-DROP MODEL WITH 70-30 TEST SPLIT")
    # print("="*60)
    
    # Set seed for reproducibility
    SEED = 42
    worker_init_fn = set_seed(SEED)
    
    # Define paths based on your setup
    base_dir = "/home/sai/Desktop/ICH_data/balanced"
    original_test_dir = os.path.join(base_dir, "test")
    
    # Your R-Drop model path
    rdrop_model_path = os.path.join(base_dir, "checkpoints_balanced_rdrop_0.2", "rdrop_best_model.pth")
    
    # OSUDA output directory
    osuda_save_dir = os.path.join(base_dir, "osuda_rdrop_adaptation_0.2")
    os.makedirs(osuda_save_dir, exist_ok=True)
    
    print(f"Loading R-Drop model from: {rdrop_model_path}")
    print(f"OSUDA results will be saved to: {osuda_save_dir}")
    
    # Check if R-Drop model exists
    if not os.path.exists(rdrop_model_path):
        print(f"ERROR: R-Drop model not found at {rdrop_model_path}")
        print("Please ensure you have trained the R-Drop model first!")
        return
    
    
    #adaptation_dir, final_test_dir = split_test_data_70_30(original_test_dir, base_dir, SEED)
    adaptation_dir="/home/sai/Desktop/ICH_data/balanced/test_adaptation_70"
    final_test_dir="/home/sai/Desktop/ICH_data/balanced/test_final_30"
    
    # Test transforms (same as in your R-Drop training)
    test_transform = transforms.Compose([
        transforms.Resize((512, 512)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.456], std=[0.224])
    ])
    
    # Step 2: Create datasets for adaptation and final testing
    print("\nSetting up datasets...")
    
    # Original full test dataset (for baseline comparison)
    original_test_dataset = ICHDataset(original_test_dir, transform=test_transform)
    original_test_loader = DataLoader(
        original_test_dataset, 
        batch_size=8,
        shuffle=False,
        num_workers=0,
        worker_init_fn=worker_init_fn
    )
    
    # Adaptation dataset (70% of test data)
    adaptation_dataset = ICHDataset(adaptation_dir, transform=test_transform)
    adaptation_loader = DataLoader(
        adaptation_dataset, 
        batch_size=8,
        shuffle=True,  # Shuffle for better adaptation
        num_workers=0,
        worker_init_fn=worker_init_fn
    )
    
    # Final test dataset (30% of test data)
    final_test_dataset = ICHDataset(final_test_dir, transform=test_transform)
    final_test_loader = DataLoader(
        final_test_dataset, 
        batch_size=8,
        shuffle=False,
        num_workers=0,
        worker_init_fn=worker_init_fn
    )
    
    print(f"Original test dataset size: {len(original_test_dataset)}")
    print(f"Adaptation dataset size (70%): {len(adaptation_dataset)}")
    print(f"Final test dataset size (30%): {len(final_test_dataset)}")
    
    # Step 3: Load the R-Drop checkpoint
    print("\nLoading R-Drop model...")
    checkpoint = torch.load(rdrop_model_path, map_location='cpu')
    
    # Initialize model with same architecture as training (dropout_prob=0.2)
    rdrop_model = CustomResNet34WithDropout(seed=SEED, dropout_prob=0.2)
    
    # Load the trained weights
    rdrop_model.load_state_dict(checkpoint['model_state_dict'])
    
    print("R-Drop model loaded successfully!")
    print(f"Model was trained for {checkpoint.get('epoch', 'unknown')} epochs")
    print(f"Best validation loss: {checkpoint.get('val_loss', 'unknown')}")
    
    # Step 4: Evaluate original R-Drop model on full test set (baseline)
    print("\nEvaluating original R-Drop model on full test set (baseline)...")
    original_full_metrics = evaluate_model(rdrop_model, original_test_loader)
    
    # Step 5: Evaluate original R-Drop model on 30% final test set (pre-adaptation)
    print("\nEvaluating original R-Drop model on 30% final test set (pre-adaptation)...")
    original_30_metrics = evaluate_model(rdrop_model, final_test_loader)
    
    # Step 6: Initialize OSUDA adapter
    print("\nInitializing OSUDA adapter...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Create a fresh copy of the model for OSUDA adaptation
    osuda_model = CustomResNet34WithDropout(seed=SEED, dropout_prob=0.2)
    osuda_model.load_state_dict(checkpoint['model_state_dict'])
    
    osuda_adapter = OSUDAAdapter(
        model=osuda_model,
        eta0=0.01,        # Initial momentum parameter
        lambda_se=0.0005,  # Self-entropy loss weight
        device=device
    )
    
    # Step 7: Apply OSUDA adaptation on 70% of test data
    print("\nStarting OSUDA adaptation on 70% of test data...")
    adaptation_history = osuda_adapter.adapt_to_target(
        target_loader=adaptation_loader,
        num_epochs=40,      # Optimal number of epochs
        learning_rate=5e-6, # Conservative learning rate
        save_dir=osuda_save_dir,
        verbose=True
    )
    
    # Step 8: Evaluate the adapted model on 30% final test set
    print("\nEvaluating OSUDA adapted model on 30% final test set...")
    adapted_final_metrics = evaluate_model(osuda_adapter.model, final_test_loader)
    
    # Step 9: Plot adaptation history
    plot_osuda_history(adaptation_history, osuda_save_dir)
    
    # Step 10: Save comprehensive results
    results_path = os.path.join(osuda_save_dir, "osuda_evaluation_results_70_30_split.txt")
    with open(results_path, 'w') as f:
        f.write(f"OSUDA Adapted R-Drop Model Evaluation Results (70-30 Split)\n")
        f.write(f"{'='*60}\n")
        f.write(f"Timestamp: {datetime.now().isoformat()}\n")
        f.write(f"Original R-Drop model: {rdrop_model_path}\n")
        f.write(f"Seed used: {SEED}\n")
        f.write(f"Adaptation data: 70% of test set ({len(adaptation_dataset)} images)\n")
        f.write(f"Final test data: 30% of test set ({len(final_test_dataset)} images)\n\n")
        
        f.write("BASELINE - Original R-Drop Model on Full Test Set:\n")
        f.write(f"Accuracy: {original_full_metrics['accuracy']:.4f}\n")
        f.write(f"F1 Score: {original_full_metrics['f1']:.4f}\n")
        f.write(f"ROC AUC: {original_full_metrics['roc_auc']:.4f}\n")
        f.write(f"Sensitivity: {original_full_metrics['sensitivity']:.4f}\n")
        f.write(f"Specificity: {original_full_metrics['specificity']:.4f}\n\n")
        
        f.write("BEFORE ADAPTATION - Original R-Drop Model on 30% Final Test Set:\n")
        f.write(f"Accuracy: {original_30_metrics['accuracy']:.4f}\n")
        f.write(f"F1 Score: {original_30_metrics['f1']:.4f}\n")
        f.write(f"ROC AUC: {original_30_metrics['roc_auc']:.4f}\n")
        f.write(f"Sensitivity: {original_30_metrics['sensitivity']:.4f}\n")
        f.write(f"Specificity: {original_30_metrics['specificity']:.4f}\n\n")
        
        f.write("AFTER ADAPTATION - OSUDA Adapted Model on 30% Final Test Set:\n")
        f.write(f"Accuracy: {adapted_final_metrics['accuracy']:.4f}\n")
        f.write(f"F1 Score: {adapted_final_metrics['f1']:.4f}\n")
        f.write(f"ROC AUC: {adapted_final_metrics['roc_auc']:.4f}\n")
        f.write(f"Sensitivity: {adapted_final_metrics['sensitivity']:.4f}\n")
        f.write(f"Specificity: {adapted_final_metrics['specificity']:.4f}\n\n")
        
        f.write("IMPROVEMENT (OSUDA vs Original on 30% Final Test Set):\n")
        f.write(f"Accuracy: {adapted_final_metrics['accuracy'] - original_30_metrics['accuracy']:+.4f}\n")
        f.write(f"F1 Score: {adapted_final_metrics['f1'] - original_30_metrics['f1']:+.4f}\n")
        f.write(f"ROC AUC: {adapted_final_metrics['roc_auc'] - original_30_metrics['roc_auc']:+.4f}\n")
        f.write(f"Sensitivity: {adapted_final_metrics['sensitivity'] - original_30_metrics['sensitivity']:+.4f}\n")
        f.write(f"Specificity: {adapted_final_metrics['specificity'] - original_30_metrics['specificity']:+.4f}\n\n")
        
        f.write("Confusion Matrices:\n")
        f.write(f"Original (30% test): \n{original_30_metrics['confusion_matrix']}\n\n")
        f.write(f"OSUDA Adapted (30% test): \n{adapted_final_metrics['confusion_matrix']}\n")
    
    # Step 11: Display final comparison
    print("\n" + "="*80)
    print("FINAL PERFORMANCE COMPARISON ON 30% TEST SET")
    print("="*80)
    print("BEFORE OSUDA ADAPTATION:")
    print(f"  Accuracy: {original_30_metrics['accuracy']:.4f}")
    print(f"  F1 Score: {original_30_metrics['f1']:.4f}")
    print(f"  ROC AUC: {original_30_metrics['roc_auc']:.4f}")
    print(f"  Sensitivity: {original_30_metrics['sensitivity']:.4f}")
    print(f"  Specificity: {original_30_metrics['specificity']:.4f}")
    
    print("\nAFTER OSUDA ADAPTATION:")
    print(f"  Accuracy: {adapted_final_metrics['accuracy']:.4f}")
    print(f"  F1 Score: {adapted_final_metrics['f1']:.4f}")
    print(f"  ROC AUC: {adapted_final_metrics['roc_auc']:.4f}")
    print(f"  Sensitivity: {adapted_final_metrics['sensitivity']:.4f}")
    print(f"  Specificity: {adapted_final_metrics['specificity']:.4f}")
    
    print("\nIMPROVEMENT:")
    print(f"  Accuracy: {adapted_final_metrics['accuracy'] - original_30_metrics['accuracy']:+.4f}")
    print(f"  F1 Score: {adapted_final_metrics['f1'] - original_30_metrics['f1']:+.4f}")
    print(f"  ROC AUC: {adapted_final_metrics['roc_auc'] - original_30_metrics['roc_auc']:+.4f}")
    print(f"  Sensitivity: {adapted_final_metrics['sensitivity'] - original_30_metrics['sensitivity']:+.4f}")
    print(f"  Specificity: {adapted_final_metrics['specificity'] - original_30_metrics['specificity']:+.4f}")
    print("="*80)
    
    print(f"\nDetailed results saved to: {results_path}")
    print("OSUDA adaptation with 70-30 test split completed successfully!")
    
    return {
        'original_full_metrics': original_full_metrics,
        'original_30_metrics': original_30_metrics,
        'adapted_final_metrics': adapted_final_metrics,
        'adaptation_history': adaptation_history,
        'adaptation_dir': adaptation_dir,
        'final_test_dir': final_test_dir
    }



if __name__ == "__main__":
   try:
       print("Starting OSUDA adaptation with 70-30 test split...")
       
       # Run the complete OSUDA pipeline
       results = main_osuda_pipeline()
       
       print("\n" + "="*80)
       print("OSUDA PIPELINE COMPLETED SUCCESSFULLY!")
       print("="*80)
       print("Files created:")
       print(f"  - Adaptation folder: {results['adaptation_dir']}")
       print(f"  - Final test folder: {results['final_test_dir']}")
       print("  - OSUDA adapted model: osuda_adapted_rdrop_model.pth")
       print("  - Evaluation results: osuda_evaluation_results_70_30_split.txt")
       print("  - Training plots: osuda_adaptation_history.png")
       print("="*80)
       
   except Exception as e:
       import traceback
       print(f"ERROR: {str(e)}")
       traceback.print_exc()