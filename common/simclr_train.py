import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
import numpy as np
import random
from resume_utils import save_state, load_state, checkpoint_due
from simple_encoder import simple_cnn_features, SIMPLE_CNN_OUT

# Configuration class for SimCLR experiment settings
class SimCLRConfig:
    def __init__(self):
        # Dataset Configuration
        # CLASSES env: "0-4" / "0-9" (CIFAR-10) or "0-99" (CIFAR-100)
        self.dataset = "CIFAR100" if os.environ.get("CLASSES", "0-4") == "0-99" else "CIFAR10"
        if os.environ.get("CLASSES") == "stl10":                  # STL-10: pretraining on the unlabeled split
            self.dataset = "STL10"
        self.cifar_classes = os.environ.get("CLASSES", "0-4")
        self.cifar100_classes = "0-99"  # Options: "0-99" for CIFAR100 (all classes)
        
        # Data Configuration
        self.normalize_data = False  # Options: True, False
        
        # Model Configuration
        self.feature_dim = int(os.environ.get("FEATURE_DIM", 8))  # representation dimension
        self.use_projection_head = os.environ["PH"] == "1"  # Options: True, False
        self.use_crl = os.environ.get("CRL", "0") == "1"  # Classical Representation Layer (the "MLP" of the ablation table)
        self.use_sigmoid = os.environ.get("SIG", "0") == "1"  # pi * sigmoid on the encoder output

        # Training Configuration
        self.train_data_size = int(os.environ.get("TRAIN_SIZE", 50000))  # e.g. 1250, 5000, 25000 for CIFAR10 0-4 (max), 50000 for 0-9 (max)
        self.batch_size = 32
        self.num_epochs = int(os.environ.get("EPOCHS", 200))
        self.learning_rate = 0.001
        self.temperature = float(os.environ.get("TEMP", 0.5))
        self.weight_decay = 1e-6
        
        # Random Seed Configuration
        self.random_seed = int(os.environ["SEED"])  # Random seed for reproducibility
        
        # Model Configuration
        self.output_dim = self.feature_dim  # For projection head
        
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

# Set the seed for reproducibility
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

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

def get_data_augmentation(config):
    """Get data augmentation pipeline based on dataset"""
    augmentation = []
    
    if config.dataset in ("CIFAR10", "CIFAR100"):
        # Common augmentations
        augmentation.extend([
            transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),
            transforms.RandomApply([
                transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
            ], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
        ])

    elif config.dataset == "STL10":
        # Common augmentations
        augmentation.extend([
            transforms.RandomResizedCrop(96, scale=(0.2, 1.0)),
            transforms.RandomApply([
                transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
            ], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
        ])
    
    # Add normalization if enabled
    normalize_transform = get_normalization_transform(config)
    if normalize_transform is not None:
        augmentation.append(normalize_transform)
    
    return augmentation

def get_dataset(config):
    """Get dataset based on configuration"""
    augmentation = get_data_augmentation(config)
    transform = TwoCropsTransform(transforms.Compose(augmentation))
    
    if config.dataset == "CIFAR10":
        train_dataset = datasets.CIFAR10(root="./data", train=True, transform=transform, download=True)

        # Select classes based on configuration
        if config.cifar_classes == "0-4":
            train_indices = [i for i, target in enumerate(train_dataset.targets) if target in [0, 1, 2, 3, 4]]
            print("Using CIFAR10 classes 0-4")
        elif config.cifar_classes == "5-9":
            train_indices = [i for i, target in enumerate(train_dataset.targets) if target in [5, 6, 7, 8, 9]]
            print("Using CIFAR10 classes 5-9")
        elif config.cifar_classes == "0-9":
            train_indices = list(range(len(train_dataset)))
            print("Using CIFAR10 classes 0-9")
        else:
            raise ValueError(f"Unknown CIFAR10 class selection: {config.cifar_classes}")

        # Limit to config.train_data_size samples
        train_indices = train_indices[:config.train_data_size]
        train_dataset = Subset(train_dataset, train_indices)

    elif config.dataset == "CIFAR100":
        train_dataset = datasets.CIFAR100(root="./data", train=True, transform=transform, download=True)

        if config.cifar100_classes == "0-99":
            train_indices = list(range(len(train_dataset)))
            print("Using CIFAR100 classes 0-99 (all classes)")
        else:
            raise ValueError(f"Unknown CIFAR100 class selection: {config.cifar100_classes}")

        # Limit to config.train_data_size samples
        train_indices = train_indices[:config.train_data_size]
        train_dataset = Subset(train_dataset, train_indices)

    elif config.dataset == "STL10":
        train_dataset = datasets.STL10(root="./data", split='unlabeled', transform=transform, download=True)
        print("Using STL10 unlabeled dataset")
        # Limit to config.train_data_size samples
        n_samples = min(config.train_data_size, len(train_dataset))
        train_dataset = Subset(train_dataset, list(range(n_samples)))
        
    else:
        raise ValueError(f"Unknown dataset: {config.dataset}")
    
    return train_dataset

# Main execution with configuration
def main():
    # Initialize configuration
    config = SimCLRConfig()
    
    # Set random seed for reproducibility
    set_seed(config.random_seed)
    
    # Print configuration
    print("="*50)
    print("SIMCLR EXPERIMENT CONFIGURATION")
    print("="*50)
    print(f"Dataset: {config.dataset}")
    if config.dataset == "CIFAR10":
        print(f"CIFAR10 Classes: {config.cifar_classes}")
    elif config.dataset == "CIFAR100":
        print(f"CIFAR100 Classes: {config.cifar100_classes}")
    print(f"Data Normalization: {config.normalize_data}")
    print(f"Use Projection Head: {config.use_projection_head}")
    print(f"Use Classical Representation Layer (CRL): {config.use_crl}")
    print(f"Feature Dimension: {config.feature_dim}")
    print(f"Batch Size: {config.batch_size}")
    print(f"Number of Epochs: {config.num_epochs}")
    print(f"Learning Rate: {config.learning_rate}")
    print(f"Temperature: {config.temperature}")
    print(f"Train Data Size: {config.train_data_size}")
    print(f"Random Seed: {config.random_seed}")
    print("="*50)
    
    # Initialize model and training components
    encoder = Encoder(config)
    

    criterion = NTXentLoss(temperature=config.temperature)
    

    optimizer = optim.Adam(list(encoder.parameters()), lr=config.learning_rate, weight_decay=config.weight_decay)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder.to(device)
    
    # Get dataset and dataloader
    train_dataset = get_dataset(config)
    train_loader = DataLoader(train_dataset, shuffle=True, batch_size=config.batch_size,
                              num_workers=int(os.environ.get("NUM_WORKERS", 0)), pin_memory=True)
    
    print(f"Training on {len(train_dataset)} samples")
    print(f"Device: {device}")
    print("Starting training...")
    
    # Training loop
    running_loss = 0
    # Resume from the full state saved at the end of the last completed epoch
    state_path = os.path.join(os.environ["CKPT_DIR"], "state_last.pth")
    start_epoch = 1
    if os.environ.get("RESUME") == "1" and os.path.exists(state_path):
        start_epoch = load_state(state_path, encoder, optimizer)
    for epoch in range(start_epoch, config.num_epochs + 1):
        encoder.train()
        
        for batch_idx, (img, _) in enumerate(train_loader):
            img_i, img_j = img[0].to(device), img[1].to(device)
            

            z_i = encoder(img_i)
            z_j = encoder(img_j)
            
            loss = criterion(z_i, z_j)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        
        # Print epoch statistics
        avg_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch}/{config.num_epochs}], Average Loss: {avg_loss:.4f}")
        running_loss = 0
        # Save checkpoint every 5 epochs
        # Checkpoint every 5 epochs up to 400, then every 100
        if checkpoint_due(epoch):
            os.makedirs(os.environ["CKPT_DIR"], exist_ok=True)
            torch.save(encoder.state_dict(), os.path.join(os.environ["CKPT_DIR"], f"ep{epoch}.pth"))
        # Full state of the last epoch for exact resumption
        os.makedirs(os.environ["CKPT_DIR"], exist_ok=True)
        save_state(state_path, encoder, optimizer, epoch)
        

class TwoCropsTransform:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, x):
        return [self.transform(x), self.transform(x)]

class ProjectionHead(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.ph = nn.Sequential(
            nn.Linear(input_dim, input_dim, bias=False),
            nn.BatchNorm1d(input_dim), 
            nn.ReLU(),
            nn.Linear(input_dim, output_dim, bias=True)
        )
    def forward(self, x):
        x = self.ph(x)
        return x
    
class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Load ResNet18 and remove the final classification layer
        if os.environ.get("ENCODER", "resnet18") == "simplecnn":
            self.features = simple_cnn_features()
            self.fc = nn.Linear(SIMPLE_CNN_OUT, config.feature_dim, bias=True)
        else:
            resnet = models.resnet18(pretrained=False)
            self.features = nn.Sequential(*list(resnet.children())[:-1])  # Remove the final fc layer
            # ResNet18's final feature dimension is 512
            self.fc = nn.Linear(512, config.feature_dim, bias=True)
        self.projection_head = ProjectionHead(config.feature_dim, config.feature_dim)
        self.use_projection_head = config.use_projection_head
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

        # Apply the same initialization strategy as in train_simclr.py
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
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
        
        if self.use_projection_head:
            x = self.projection_head(x)
        
        return x

class NTXentLoss(nn.Module):
    def __init__(self, temperature):
        super().__init__()
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss()
    def forward(self, z_i, z_j):
        batch_size = z_i.size(0)

        z = torch.cat((z_i, z_j), dim=0)
        z = nn.functional.normalize(z, dim=1)
        similarity_matrix = torch.mm(z, z.T) / self.temperature
 
        labels = torch.cat([torch.arange(batch_size) for _ in range(2)], dim=0).to(z.device)
        labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()

        mask = torch.eye(labels.shape[0], dtype=torch.bool).to(z.device)
        labels = labels[~mask].view(labels.shape[0], -1)

        similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)
        
        positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)
        negatives = similarity_matrix[~labels.bool()].view(labels.shape[0], -1)
        
        logits = torch.cat([positives, negatives], dim=1)
        labels = torch.zeros(logits.shape[0], dtype=torch.long).to(z.device)
        
        return self.criterion(logits, labels)

if __name__ == "__main__":
    main()

