import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset, TensorDataset
import numpy as np
import random
import time
import argparse

# Configuration class for SimCLR evaluation settings
class SimCLREvalConfig:
    def __init__(self):
        # Dataset Configuration
        self.dataset = "CIFAR10"  # Options: "CIFAR10", "CIFAR100", "STL10"
        self.cifar_classes = "0-4"  # Options: "0-4", "5-9", "0-9" for CIFAR10
        self.cifar100_classes = "0-99"  # Options: "0-99" for CIFAR100 (all classes)
        
        # Data Configuration
        self.normalize_data = False  # Options: True, False
        
        # Model Configuration
        self.model_path = os.environ["CKPT"]  # Path to trained encoder
        self.feature_dim = int(os.environ.get("FEATURE_DIM", 8))  # must match training
        self.use_crl = False  # Options: True, False (Classical Representation Layer)
        self.use_sigmoid = False # Options: True, False

        # Training Configuration
        self.train_data_size = 50000  # Options: 5000, 10000, 15000, 20000, 25000 for CIFAR10 0-4/5-9, 50000 for 0-9
        self.batch_size = 256
        self.num_epochs = 100
        self.learning_rate = 1e-3
        self.schedule = [60, 80]  # Learning rate schedule milestones
        self.weight_decay = 1e-6
        
        # Evaluation Configuration
        self.eval_split = "test"  # Options: "test", "train_unlabel" for CIFAR10
        
    def get_num_classes(self):
        """Return the number of classes based on dataset and class selection"""
        if self.dataset == "CIFAR10":
            if self.cifar_classes == "0-9":
                return 10
            return 5  # Both 0-4 and 5-9 have 5 classes
        elif self.dataset == "CIFAR100":
            return 100
        elif self.dataset == "STL10":
            return 10
        else:
            raise ValueError(f"Unknown dataset: {self.dataset}")

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
set_seed(0)

def adjust_learning_rate(optimizer, epoch, args):
    lr = args.lr
    for milestone in args.schedule:
        lr *= 0.1 if epoch >= milestone else 1.
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr

class Downstream(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, output_dim)
    def forward(self, x):
        x = self.fc1(x)
        return x

# Data preparation functions
def get_normalization_transform(config):
    """Get normalization transform based on dataset and normalization setting"""
    if not config.normalize_data:
        return None
    
    if config.dataset == "CIFAR10":
        return transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                                   std=[0.2023, 0.1994, 0.2010])
    elif config.dataset == "CIFAR100":
        return transforms.Normalize(mean=[0.5071, 0.4867, 0.4408],
                                   std=[0.2675, 0.2565, 0.2761])
    elif config.dataset == "STL10":
        return transforms.Normalize(mean=[0.4467, 0.4398, 0.4066],
                                   std=[0.2242, 0.2215, 0.2239])
    else:
        raise ValueError(f"Unknown dataset: {config.dataset}")

def get_transform(config):
    """Get transform pipeline based on dataset and normalization setting"""
    transform_list = []
    
    transform_list.append(transforms.ToTensor())
    
    # Add normalization if enabled
    normalize_transform = get_normalization_transform(config)
    if normalize_transform is not None:
        transform_list.append(normalize_transform)
    
    return transforms.Compose(transform_list)

def remap_labels(subset, config):
    """Remap labels for CIFAR10 classes 5-9 to 0-4"""
    if config.dataset == "CIFAR10" and config.cifar_classes == "5-9" and config.cifar_classes != "0-9":
        for i in range(len(subset)):
            img, label = subset.dataset[subset.indices[i]]
            if label == 5:
                new_label = 0
            elif label == 6:
                new_label = 1
            elif label == 7:
                new_label = 2
            elif label == 8:
                new_label = 3
            elif label == 9:
                new_label = 4
            subset.dataset.targets[subset.indices[i]] = new_label

class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Load ResNet18 and remove the final classification layer
        resnet = models.resnet18(pretrained=False)
        self.features = nn.Sequential(*list(resnet.children())[:-1])  # Remove the final fc layer
        # ResNet18's final feature dimension is 512
        self.fc = nn.Linear(512, config.feature_dim, bias=True)
        
        # Classical Representation Layer (CRL) - optional
        if config.use_crl:
            self.crl = nn.Sequential(
                nn.Linear(config.feature_dim, config.feature_dim, bias=True),
                nn.LeakyReLU(),
                nn.Linear(config.feature_dim, config.feature_dim, bias=True),
                nn.LeakyReLU()
            )
        else:
            self.crl = None
        
        if config.use_sigmoid:
            self.sigmoid = torch.nn.Sigmoid()
        else:
            self.sigmoid = None

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)  # Flatten the features
        x = self.fc(x)
        
        # Apply sigmoid if enabled
        if self.sigmoid is not None:
            x = self.sigmoid(x)
            x = x * np.pi
        
        # Apply CRL if enabled
        if self.crl is not None:
            x = self.crl(x)
        
        return x

# Main evaluation function
def main():
    # Initialize configuration
    config = SimCLREvalConfig()
    
    # Print configuration
    print("="*50)
    print("SIMCLR EVALUATION CONFIGURATION")
    print("="*50)
    print(f"Dataset: {config.dataset}")
    if config.dataset == "CIFAR10":
        print(f"CIFAR10 Classes: {config.cifar_classes}")
    elif config.dataset == "CIFAR100":
        print(f"CIFAR100 Classes: {config.cifar100_classes}")
    print(f"Data Normalization: {config.normalize_data}")
    print(f"Model Path: {config.model_path}")
    print(f"Use Classical Representation Layer (CRL): {config.use_crl}")
    print(f"Training Data Size: {config.train_data_size}")
    print(f"Evaluation Split: {config.eval_split}")
    print(f"Feature Dimension: {config.feature_dim}")
    print(f"Batch Size: {config.batch_size}")
    print(f"Number of Epochs: {config.num_epochs}")
    print(f"Learning Rate: {config.learning_rate}")
    print("="*50)
    
    # Get transform
    transform_pre = get_transform(config)
    
    # Load datasets based on configuration
    if config.dataset == "CIFAR10":
        # Training dataset
        train_dataset = datasets.CIFAR10(root="./data", train=True, transform=transform_pre, download=True)

        if config.cifar_classes == "0-4":
            train_indices = [i for i, t in enumerate(train_dataset.targets) if t in [0, 1, 2, 3, 4]]
            print("Using CIFAR10 classes 0-4 for training")
        elif config.cifar_classes == "5-9":
            train_indices = [i for i, t in enumerate(train_dataset.targets) if t in [5, 6, 7, 8, 9]]
            print("Using CIFAR10 classes 5-9 for training")
        elif config.cifar_classes == "0-9":
            train_indices = list(range(len(train_dataset)))
            print("Using CIFAR10 classes 0-9 for training")
        else:
            raise ValueError(f"Unknown CIFAR10 class selection: {config.cifar_classes}")

        train_loader_dataset = Subset(train_dataset, train_indices[:config.train_data_size])
        remap_labels(train_loader_dataset, config)

        # Evaluation dataset
        if config.eval_split == "test":
            eval_dataset = datasets.CIFAR10(root="./data", train=False, transform=transform_pre, download=True)
            if config.cifar_classes == "0-4":
                eval_indices = [i for i, t in enumerate(eval_dataset.targets) if t in [0, 1, 2, 3, 4]]
            elif config.cifar_classes == "5-9":
                eval_indices = [i for i, t in enumerate(eval_dataset.targets) if t in [5, 6, 7, 8, 9]]
            else:  # 0-9
                eval_indices = list(range(len(eval_dataset)))
            eval_dataset = Subset(eval_dataset, eval_indices)
            print("Using CIFAR10 test set for evaluation")
        else:  # train_unlabel
            eval_dataset = Subset(train_dataset, train_indices[config.train_data_size:])
            print(f"Using CIFAR10 train_unlabel set for evaluation (remaining {len(eval_dataset)} samples)")
        remap_labels(eval_dataset, config)

    elif config.dataset == "CIFAR100":
        # Training dataset
        train_dataset = datasets.CIFAR100(root="./data", train=True, transform=transform_pre, download=True)

        if config.cifar100_classes == "0-99":
            train_indices = list(range(len(train_dataset)))
            print("Using CIFAR100 classes 0-99 for training")
        else:
            raise ValueError(f"Unknown CIFAR100 class selection: {config.cifar100_classes}")

        train_loader_dataset = Subset(train_dataset, train_indices[:config.train_data_size])

        # Evaluation dataset
        if config.eval_split == "test":
            eval_dataset = datasets.CIFAR100(root="./data", train=False, transform=transform_pre, download=True)
            print("Using CIFAR100 test set for evaluation")
        else:  # train_unlabel
            eval_dataset = Subset(train_dataset, train_indices[config.train_data_size:])
            print(f"Using CIFAR100 train_unlabel set for evaluation (remaining {len(eval_dataset)} samples)")

    elif config.dataset == "STL10":
        # Training dataset
        train_loader_dataset = datasets.STL10(root="./data", split='train', transform=transform_pre, download=True)
        print("Using STL10 train set for training")
        
        # Evaluation dataset
        eval_dataset = datasets.STL10(root="./data", split='test', transform=transform_pre, download=True)
        print("Using STL10 test set for evaluation")
        
    else:
        raise ValueError(f"Unknown dataset: {config.dataset}")
    
    train_loader = DataLoader(train_loader_dataset, shuffle=True, batch_size=config.batch_size)
    eval_loader = DataLoader(eval_dataset, shuffle=False, batch_size=config.batch_size)
    
    # Initialize models
    encoder = Encoder(config)
    
    encoder.load_state_dict(torch.load(config.model_path, map_location='cpu'), strict=False)
    
    # Freeze encoder parameters
    for param in encoder.parameters():
        param.requires_grad = False
    
    # Initialize downstream classifier
    num_classes = config.get_num_classes()
    downstream = Downstream(input_dim=config.feature_dim, output_dim=num_classes)
    
    criterion = nn.CrossEntropyLoss()
    
    class Args:
        def __init__(self, config):
            self.lr = config.learning_rate
            self.schedule = config.schedule
            self.epochs = config.num_epochs
    
    args = Args(config)
    optimizer = optim.Adam(downstream.parameters(), lr=args.lr, weight_decay=config.weight_decay)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder.to(device)
    downstream.to(device)
    
    print(f"Training on {len(train_loader_dataset)} samples")
    print(f"Evaluating on {len(eval_dataset)} samples")
    print(f"Device: {device}")
    print(f"Number of classes: {num_classes}")
    print("Starting evaluation...")
    
    # Training loop
    # Compute frozen representations once (encoder is frozen and inputs are not augmented);
    # the 100-epoch linear evaluation below is unchanged
    def extract(dataset):
        feats, labels = [], []
        with torch.no_grad():
            for img, label in DataLoader(dataset, shuffle=False, batch_size=config.batch_size):
                encoded = encoder(img.to(device))
                f = encoded
                feats.append(f.float().cpu())
                labels.append(label)
        return TensorDataset(torch.cat(feats), torch.cat(labels))
    encoder.eval()
    feat_start_time = time.time()
    train_loader = DataLoader(extract(train_loader_dataset), shuffle=True, batch_size=config.batch_size)
    eval_loader = DataLoader(extract(eval_dataset), shuffle=False, batch_size=config.batch_size)
    print(f"Feature extraction time: {time.time() - feat_start_time:.2f}s")
    encoder = nn.Identity()

    num_epochs = args.epochs
    best_acc = 0
    best_epoch = 0
    
    for epoch in range(num_epochs):
        adjust_learning_rate(optimizer, epoch, args)
        current_lr = optimizer.param_groups[0]['lr']
        
        encoder.eval()
        downstream.train()
        epoch_loss = 0
        
        for img, label in train_loader:
            img, label = img.to(device), label.to(device)
            optimizer.zero_grad()
            out = downstream(encoder(img))
            loss = criterion(out, label)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss/len(train_loader):.4f}, LR: {current_lr:.6f}")
        
        # Evaluation
        correct, total = 0, 0
        correct_by_label = [0] * num_classes
        total_by_label = [0] * num_classes
        
        with torch.no_grad():
            for img, label in eval_loader:
                img, label = img.to(device), label.to(device)
                out = downstream(encoder(img))
                pred = out.argmax(dim=1)
                correct += (pred == label).sum().item()
                total += label.size(0)
                
                for lbl in range(num_classes):
                    mask = (label == lbl)
                    correct_by_label[lbl] += (pred[mask] == lbl).sum().item()
                    total_by_label[lbl] += mask.sum().item()
                    
        acc = 100 * correct / total
        print(f"Evaluation accuracy: {acc:.2f}%")
        print("Per-label Accuracy:")
        for lbl in range(num_classes):
            acc_lbl = 100 * correct_by_label[lbl] / total_by_label[lbl] if total_by_label[lbl] else 0
            print(f"Label {lbl}: {acc_lbl:.2f}%")
            
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch + 1
            
    print(f"Best epoch: {best_epoch}")
    print(f"Best accuracy: {best_acc:.2f}%")

if __name__ == "__main__":
    main()




