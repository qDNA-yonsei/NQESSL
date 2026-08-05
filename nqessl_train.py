import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
import numpy as np
import random
import time
import pennylane as qml
from itertools import product
import Unitary

# Configuration class for different experiment settings
class Config:
    def __init__(self):
        # model Configuration
        self.similarity_metric = "fidelity" 
        self.embedding = "ZZ1"  
        # Dataset Configuration
        self.dataset = "CIFAR10"  # Options: "CIFAR10", "CIFAR100", "STL10"
        self.cifar_classes = "0-4"  # Options: "0-4", "5-9", "0-9" for CIFAR10
        self.cifar100_classes = "0-99"  # Options: "0-99" for CIFAR100 (all classes)
        
        # Data Configuration
        self.normalize_data = False  # Options: True, False
        
        # Training Configuration
        self.batch_size = 32
        self.num_epochs = 100
        self.learning_rate = 0.001
        self.temperature = 0.2

        # Random Seed Configuration
        self.random_seed = 0  # Random seed for reproducibility
        
        # Model Configuration
        self.num_qubits = 8
        self.feature_dim = 8
        
# Set the seed for reproducibility
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# data augmentation
class TwoCropsTransform:
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, x):
        return [self.transform(x), self.transform(x)]

config = Config()
dev = qml.device('default.qubit', wires=config.num_qubits)
@qml.qnode(dev, interface="torch")
def circuit(inputs): 
    if config.embedding == "ZZ1":
        Unitary.ZZEmbedding_1(inputs[0:8])
        Unitary.ZZEmbedding_inverse_1(inputs[8:16])
    elif config.embedding == "ZZ2":
        Unitary.ZZEmbedding_2(inputs[0:8])
        Unitary.ZZEmbedding_inverse_2(inputs[8:16])
    elif config.embedding == "ZZ3":
        Unitary.ZZEmbedding_3(inputs[0:8])
        Unitary.ZZEmbedding_inverse_3(inputs[8:16])
    elif config.embedding == "ZZEmbedding_dim2_qubit2_layer1":
        Unitary.ZZEmbedding_dim2_qubit2_layer1(inputs[0:2])
        Unitary.ZZEmbedding_dim2_qubit2_layer1_inverse(inputs[2:4])
    elif config.embedding == "ZZEmbedding_dim4_qubit4_layer1":
        Unitary.ZZEmbedding_dim4_qubit4_layer1(inputs[0:4])
        Unitary.ZZEmbedding_dim4_qubit4_layer1_inverse(inputs[4:8])
    elif config.embedding == "ZZEmbedding_dim6_qubit6_layer1":
        Unitary.ZZEmbedding_dim6_qubit6_layer1(inputs[0:6])
        Unitary.ZZEmbedding_dim6_qubit6_layer1_inverse(inputs[6:12])
    elif config.embedding == "ZZ_dim10_qubit10_layer1":
        Unitary.ZZEmbedding_dim10_qubit10_layer1(inputs[0:10])
        Unitary.ZZEmbedding_dim10_qubit10_layer1_inverse(inputs[10:20])
    return qml.probs()    

# Main execution with configuration
def main():
    # Set random seed for reproducibility
    set_seed(config.random_seed)
    
    # Print configuration
    print("="*50)
    print("EXPERIMENT CONFIGURATION")
    print("="*50)
    print(f"Dataset: {config.dataset}")
    if config.dataset == "CIFAR10":
        print(f"CIFAR10 Classes: {config.cifar_classes}")
    elif config.dataset == "CIFAR100":
        print(f"CIFAR100 Classes: {config.cifar100_classes}")
    print(f"Data Normalization: {config.normalize_data}")
    print(f"Batch Size: {config.batch_size}")
    print(f"Number of Epochs: {config.num_epochs}")
    print(f"Learning Rate: {config.learning_rate}")
    print(f"Temperature: {config.temperature}")
    print(f"Random Seed: {config.random_seed}")
    print("="*50)

    # Initialize model and training components
    encoder = Encoder(config)
    
    criterion = NTXentLoss(temperature=config.temperature, config=config)

    optimizer = optim.Adam(
        list(encoder.parameters()),
        lr=config.learning_rate,
        weight_decay=1e-6,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder.to(device)
    
    # Get dataset and dataloader
    train_dataset = get_dataset(config)
    train_loader = DataLoader(train_dataset, shuffle=True, batch_size=config.batch_size)
    
    print(f"Training on {len(train_dataset)} samples")
    print(f"Device: {device}")
    print("Starting training...")
    
    # Start time tracking
    training_start_time = time.time()
    
    # Training loop
    running_loss = 0
    for epoch in range(1, config.num_epochs + 1):
        epoch_start_time = time.time()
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
            
        avg_loss = running_loss / len(train_loader)
        epoch_elapsed_time = time.time() - epoch_start_time
        print(f"Epoch [{epoch}/{config.num_epochs}], Average Loss: {avg_loss:.4f}, Time: {epoch_elapsed_time:.2f}s")
        running_loss = 0

    # Save final model
    norm_suffix = "norm" if config.normalize_data else "unnorm"
    if config.dataset == "CIFAR10":
        torch.save(
            encoder.state_dict(),
            f"./nqessl/encoder_{config.embedding}_{config.similarity_metric}_{config.dataset}_{config.cifar_classes}_{norm_suffix}_{config.batch_size}_{config.temperature}_seed{config.random_seed}_final.pth",
        )
    elif config.dataset == "CIFAR100":
        torch.save(
            encoder.state_dict(),
            f"./nqessl/encoder_{config.embedding}_{config.similarity_metric}_{config.dataset}_{config.cifar100_classes}_{norm_suffix}_{config.batch_size}_{config.temperature}_seed{config.random_seed}_final.pth",
        )
    elif config.dataset == "STL10":
        torch.save(
            encoder.state_dict(),
            f"./nqessl/encoder_{config.embedding}_{config.similarity_metric}_{config.dataset}_{norm_suffix}_{config.batch_size}_{config.temperature}_seed{config.random_seed}_final.pth",
        )
    
    # Calculate and print total training time
    total_training_time = time.time() - training_start_time
    hours = int(total_training_time // 3600)
    minutes = int((total_training_time % 3600) // 60)
    seconds = int(total_training_time % 60)
    
    print("="*50)
    print("TRAINING COMPLETED")
    print("="*50)
    print(f"Total training time: {hours}h {minutes}m {seconds}s ({total_training_time:.2f} seconds)")
    print(f"Average time per epoch: {total_training_time / config.num_epochs:.2f} seconds")
    print("Encoder model saved.")

class Encoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        # Load ResNet18 and remove the final classification layer
        resnet = models.resnet18(pretrained=False)
        self.features = nn.Sequential(*list(resnet.children())[:-1])  # Remove the final fc layer
        # ResNet18's final feature dimension is 512
        self.fc = nn.Linear(512, config.feature_dim, bias=True)
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)  
        x = self.fc(x)
        x = torch.sigmoid(x)
        out = x * np.pi
        return out

class NTXentLoss(nn.Module):
    def __init__(self, temperature, config):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss()
        self.temperature = temperature
        self.config = config

    def forward(self, z_i, z_j):
        batch_size = z_i.size(0)

        # Select similarity metric based on configuration
        if self.config.similarity_metric == "fidelity":
        
            indices = list(product(range(batch_size), repeat=2))  # All (i, j)

            similarity_matrix = torch.empty((2*batch_size,2*batch_size), device=z_i.device) # shape: [2N, 2N]

            # Get the pairs
            z_i_pairs = torch.stack([z_i[i] for i, j in indices])  # shape: [N^2, rep.vec.]
            z_j_pairs = torch.stack([z_j[j] for i, j in indices])  # shape: [N^2, rep.vec.]
            z_i_2_pairs = torch.stack([z_i[j] for i, j in indices])  # shape: [N^2, rep.vec.]
            z_j_2_pairs = torch.stack([z_j[i] for i, j in indices])  # shape: [N^2, rep.vec.]
            # Concatenate along the feature dimension
            z_pairs_inter_1 = torch.cat([z_i_pairs, z_j_pairs], dim=1)  # shape: [N^2, 2*rep.vec.]
            z_pairs_inter_2 = torch.cat([z_i_2_pairs, z_j_2_pairs], dim=1)  # shape: [N^2, 2*rep.vec.]
            z_pairs_intra_i = torch.cat([z_i_pairs, z_i_2_pairs], dim=1)  # shape: [N^2, 2*rep.vec.]
            z_pairs_intra_j = torch.cat([z_j_pairs, z_j_2_pairs], dim=1)  # shape: [N^2, 2*rep.vec.]
        
            sim11=circuit(z_pairs_intra_i.transpose(0,1))[:,0].reshape(batch_size,batch_size)
            sim12=circuit(z_pairs_inter_1.transpose(0,1))[:,0].reshape(batch_size,batch_size)
            sim21=circuit(z_pairs_inter_2.transpose(0,1))[:,0].reshape(batch_size,batch_size)
            sim22=circuit(z_pairs_intra_j.transpose(0,1))[:,0].reshape(batch_size,batch_size)
            similarity_matrix[0:batch_size,0:batch_size] = sim11 / self.temperature
            similarity_matrix[0:batch_size,batch_size:2*batch_size] = sim12 / self.temperature
            similarity_matrix[batch_size:2*batch_size,0:batch_size] = sim21 / self.temperature
            similarity_matrix[batch_size:2*batch_size,batch_size:2*batch_size] = sim22 / self.temperature

            labels = torch.cat([torch.arange(batch_size) for _ in range(2)], dim=0).to(z_i.device)
            labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
        
            mask = torch.eye(labels.shape[0], dtype=torch.bool).to(z_i.device)
            labels = labels[~mask].view(labels.shape[0], -1)
        
            similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)
            positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)
            negatives = similarity_matrix[~labels.bool()].view(labels.shape[0], -1)
            
            logits = torch.cat([positives, negatives], dim=1)
            labels = torch.zeros(logits.shape[0], dtype=torch.long).to(z_i.device)

            return self.criterion(logits, labels)
        else:
            raise ValueError(f"Unknown similarity metric: {self.config.similarity_metric}")

class ProjectionHead(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.ph = nn.Sequential(
            nn.Linear(input_dim, input_dim, bias=False),
            nn.BatchNorm1d(input_dim),
            nn.ReLU(),
            nn.Linear(input_dim, output_dim, bias=True),
        )

    def forward(self, x):
        return self.ph(x)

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
    
    if config.dataset == "STL10":
        augmentation.extend([
            transforms.RandomResizedCrop(96, scale=(0.2, 1.0)),
            transforms.RandomApply([
                transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
            ], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
        ])
    
    elif config.dataset == "CIFAR10" or config.dataset == "CIFAR100":
        augmentation.extend([
            transforms.RandomResizedCrop(32, scale=(0.2, 1.0)),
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
            print("Using CIFAR10 classes 0-9 (all classes)")
        else:
            raise ValueError(f"Unknown CIFAR10 class selection: {config.cifar_classes}")

        train_dataset = Subset(train_dataset, train_indices)

    elif config.dataset == "CIFAR100":
        train_dataset = datasets.CIFAR100(root="./data", train=True, transform=transform, download=True)

        if config.cifar100_classes == "0-99":
            train_indices = list(range(len(train_dataset)))
            print("Using CIFAR100 classes 0-99 (all classes)")
        else:
            raise ValueError(f"Unknown CIFAR100 class selection: {config.cifar100_classes}")

        train_dataset = Subset(train_dataset, train_indices)

    elif config.dataset == "STL10":
        train_dataset = datasets.STL10(root="./data", split='unlabeled', transform=transform, download=True)
        print("Using STL10 unlabeled dataset")
        
    else:
        raise ValueError(f"Unknown dataset: {config.dataset}")
    
    return train_dataset

if __name__ == "__main__":
    main()

