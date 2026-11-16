import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset
import numpy as np
import random
from resume_utils import save_state, load_state, checkpoint_due
# QSSL_CLOSED_FORM=1: compute the 1-qubit Z readout of the angle embedding as cos(y) (valid for qnn = False)
CLOSED_FORM = os.environ.get("QSSL_CLOSED_FORM") == "1"
# QNN=1 / PH=1: the original QSSL configuration (trainable quantum representation layer, projection head); default off,
# which is the "best variant" used so far. QSSL_FAST_QNN=1 replaces the PennyLane layer by the exact batched
# simulation in qssl_fast_qnn.py (same circuit and parameter name; checked against PennyLane in tests/check_qssl_fast_qnn.py)
FAST_QNN = os.environ.get("QSSL_FAST_QNN") == "1"
# SIG=0: feed the raw fc outputs to the angle embedding instead of pi * sigmoid (ablation table; default 1 as before)
USE_SIGMOID = os.environ.get("SIG", "1") == "1"
import time
import pennylane as qml
import Unitary

# Configuration class for different experiment settings
class Config:
    def __init__(self):
        # model Configuration
        self.representation = "Z"
        self.similarity_metric = "cosine"
        self.qnn = os.environ.get("QNN", "0") == "1"
        self.use_projection_head = os.environ.get("PH", "0") == "1"  # Whether to use a projection head on top of representations
        self.embedding = "Angle"
        # Dataset Configuration
        # CLASSES env: "0-4" / "0-9" (CIFAR-10) or "0-99" (CIFAR-100)
        self.dataset = "CIFAR100" if os.environ.get("CLASSES", "0-4") == "0-99" else "CIFAR10"
        self.cifar_classes = os.environ.get("CLASSES", "0-4")
        
        # Data Configuration
        self.normalize_data = False  # Options: True, False
        
        # Training Configuration
        self.batch_size = 32
        self.num_epochs = int(os.environ.get("EPOCHS", 200))
        self.learning_rate = 0.001
        self.temperature = float(os.environ.get("TEMP", 0.5))
        
        # Random Seed Configuration
        self.random_seed = int(os.environ["SEED"])  # Random seed for reproducibility
        
        # Model Configuration
        self.num_qubits = 8
        self.feature_dim = 8
        
    def get_representation_operators_count(self):
        """Return the number of measurement operators for each representation type"""
        if self.representation == "Z":
            return 8  # 8 qubits * 1 Pauli operators
        else:
            raise ValueError(f"Unknown representation type: {self.representation}")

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

# representation - Conditional based on configuration
def get_measurement_operators(config):
    """
    Generate measurement operators based on representation type configuration
    """
    num_qubits = config.num_qubits

    # Generate single-qubit Z operators
    single_qubit_ops_Z = []
    for i in range(num_qubits):
        single_qubit_ops_Z.extend([qml.Z(i)])

    # Return operators based on representation type
    if config.representation == "Z":
        print(f"Using 1-qubit Z representation with {len(single_qubit_ops_Z)} operators")
        return single_qubit_ops_Z
    else:
        raise ValueError(f"Unknown representation type: {config.representation}")

# Main execution with configuration
def main():
    # Initialize configuration
    config = Config()
    
    # Set random seed for reproducibility
    set_seed(config.random_seed)
    
    # Print configuration
    print("="*50)
    print("EXPERIMENT CONFIGURATION")
    print("="*50)
    print(f"representation Type: {config.representation}")
    print(f"Dataset: {config.dataset}")
    if config.dataset == "CIFAR10":
        print(f"CIFAR10 Classes: {config.cifar_classes}")
    print(f"Data Normalization: {config.normalize_data}")
    print(f"Batch Size: {config.batch_size}")
    print(f"Number of Epochs: {config.num_epochs}")
    print(f"Learning Rate: {config.learning_rate}")
    print(f"Temperature: {config.temperature}")
    print(f"Random Seed: {config.random_seed}")
    print(f"Use Projection Head: {config.use_projection_head}")
    print(f"Sigmoid: {USE_SIGMOID}")
    print(f"QNN representation layer: {config.qnn}{' (fast exact simulation)' if config.qnn and FAST_QNN else ''}")
    print("="*50)
    
    # Pre-compute operators based on configuration
    MEASUREMENT_OPS = get_measurement_operators(config)
    dev = qml.device('default.qubit', wires=config.num_qubits)
        
    if config.qnn:
        @qml.qnode(dev, interface="torch")
        def circuit(inputs, weights):
            if config.embedding == 'Angle':
                Unitary.AngleEmbedding(inputs)
            else:
                raise ValueError(f"Unknown embedding type: {config.embedding}")
            Unitary.QNN(weights)
            return tuple(qml.expval(op) for op in MEASUREMENT_OPS)
            
    else: 
        @qml.qnode(dev, interface="torch")
        def circuit(inputs):
            if config.embedding == 'Angle':
                Unitary.AngleEmbedding(inputs)
            else:
                raise ValueError(f"Unknown embedding type: {config.embedding}")
            return tuple(qml.expval(op) for op in MEASUREMENT_OPS)

    # Initialize model and training components
    encoder = Encoder(config, circuit)
    # Initialize projection head if enabled
    projection_head = None
    if config.use_projection_head:
        projection_head = ProjectionHead(
            input_dim=config.get_representation_operators_count(),
            output_dim=config.get_representation_operators_count(),
        )
        print("Using projection head")
    else:
        print("Not using projection head")

    criterion = NTXentLoss(temperature=config.temperature, config=config)
    # Optimizer includes projection head parameters if used
    if projection_head is not None:
        optimizer = optim.Adam(
            list(encoder.parameters()) + list(projection_head.parameters()),
            lr=config.learning_rate,
            weight_decay=1e-6,
        )
    else:
        optimizer = optim.Adam(
            list(encoder.parameters()),
            lr=config.learning_rate,
            weight_decay=1e-6,
        )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder.to(device)
    if projection_head is not None:
        projection_head.to(device)
    
    # Get dataset and dataloader
    train_dataset = get_dataset(config)
    train_loader = DataLoader(train_dataset, shuffle=True, batch_size=config.batch_size,
                              num_workers=int(os.environ.get("NUM_WORKERS", 0)), pin_memory=True)
    
    print(f"Training on {len(train_dataset)} samples")
    print(f"Device: {device}")
    print("Starting training...")
    
    # Start time tracking
    training_start_time = time.time()
    
    # Training loop
    running_loss = 0
    # Resume from the full state saved at the end of the last completed epoch
    state_path = os.path.join(os.environ["CKPT_DIR"], "state_last.pth")
    start_epoch = 1
    # the projection head is part of the resumable state when it is used
    stateful = encoder if projection_head is None else nn.ModuleDict({"encoder": encoder, "projection_head": projection_head})
    if os.environ.get("RESUME") == "1" and os.path.exists(state_path):
        start_epoch = load_state(state_path, stateful, optimizer)
    for epoch in range(start_epoch, config.num_epochs + 1):
        epoch_start_time = time.time()
        encoder.train()
        if projection_head is not None:
            projection_head.train()
        for batch_idx, (img, _) in enumerate(train_loader):
            img_i, img_j = img[0].to(device), img[1].to(device)
        
            if config.qnn:
                if projection_head is not None:
                    z_i = projection_head(encoder(img_i))
                    z_j = projection_head(encoder(img_j))
                else:
                    z_i = encoder(img_i)
                    z_j = encoder(img_j)

            elif CLOSED_FORM:
                # <Z_a> after RX(y_a)|0> is cos(y_a): same features as the PennyLane circuit below, without the
                # single-threaded simulation (float64, as returned by the circuit)
                base_i = torch.cos(encoder(img_i).double())
                base_j = torch.cos(encoder(img_j).double())
                if projection_head is not None:      # the head is float32; the closed-form readout is float64
                    z_i = projection_head(base_i.float())
                    z_j = projection_head(base_j.float())
                else:
                    z_i, z_j = base_i, base_j
            else:
                base_i = circuit(encoder(img_i).transpose(0,1))
                base_j = circuit(encoder(img_j).transpose(0,1))
                
                base_i = torch.cat([z.unsqueeze(1) for z in base_i], dim=1)
                base_j = torch.cat([z.unsqueeze(1) for z in base_j], dim=1)

                if projection_head is not None:
                    z_i = projection_head(base_i)
                    z_j = projection_head(base_j)
                else:
                    z_i, z_j = base_i, base_j
        
            loss = criterion(z_i, z_j)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
        avg_loss = running_loss / len(train_loader)
        epoch_elapsed_time = time.time() - epoch_start_time
        print(f"Epoch [{epoch}/{config.num_epochs}], Average Loss: {avg_loss:.4f}, Time: {epoch_elapsed_time:.2f}s")
        running_loss = 0
        # Save checkpoint every 5 epochs
        # Checkpoint every 5 epochs up to 400, then every 100
        if checkpoint_due(epoch):
            os.makedirs(os.environ["CKPT_DIR"], exist_ok=True)
            torch.save(encoder.state_dict(), os.path.join(os.environ["CKPT_DIR"], f"ep{epoch}.pth"))
        # Full state of the last epoch for exact resumption
        os.makedirs(os.environ["CKPT_DIR"], exist_ok=True)
        save_state(state_path, stateful, optimizer, epoch)

        # Save model after each epoch
        # norm_suffix = "norm" if config.normalize_data else "unnorm"
        # if config.dataset == "CIFAR10":
        #     torch.save(encoder.state_dict(), f"./final/qssl_encoder_{config.representation}_{config.dataset}_{config.cifar_classes}_{norm_suffix}_{config.temperature}_seed{config.random_seed}_{epoch}.pth")
        # elif config.dataset == "STL10":
        #     torch.save(encoder.state_dict(), f"./final/qssl_encoder_{config.representation}_{config.dataset}_{norm_suffix}_{config.temperature}_seed{config.random_seed}_{epoch}.pth")

    # Save final model
    norm_suffix = "norm" if config.normalize_data else "unnorm"
    qnn_suffix = "qnn" if config.qnn else "noqnn"
    ph_suffix = "ph" if config.use_projection_head else "noph"
    if config.dataset == "CIFAR10":
        torch.save(
            encoder.state_dict(),
            f"./final/qssl_encoder_{config.representation}_{config.embedding}_{config.similarity_metric}_{qnn_suffix}_{ph_suffix}_"
            f"{config.dataset}_{config.cifar_classes}_{norm_suffix}_{config.temperature}_seed{config.random_seed}_final.pth",
        )
    elif config.dataset == "STL10":
        torch.save(
            encoder.state_dict(),
            f"./final/qssl_encoder_{config.representation}_{config.embedding}_{config.similarity_metric}_{qnn_suffix}_{ph_suffix}_"
            f"{config.dataset}_{norm_suffix}_{config.temperature}_seed{config.random_seed}_final.pth",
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
    def __init__(self, config, circuit):
        super().__init__()
        # Load ResNet18 and remove the final classification layer
        resnet = models.resnet18(pretrained=False)
        self.features = nn.Sequential(*list(resnet.children())[:-1])  # Remove the final fc layer
        # ResNet18's final feature dimension is 512
        self.fc = nn.Linear(512, config.feature_dim, bias=True)
     
        if config.qnn and FAST_QNN:
            from qssl_fast_qnn import FastQRL
            self.qrl = FastQRL()
        elif config.qnn:
            self.qrl = qml.qnn.TorchLayer(circuit, weight_shapes={"weights": 4*config.num_qubits})
        else:
            self.qrl = None
    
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
        out = torch.sigmoid(x) * np.pi if USE_SIGMOID else x
        if FAST_QNN and self.qrl is not None:
            out = self.qrl(out)
        elif self.qrl is not None:
            out = self.qrl(inputs=out.transpose(0,1))
            out = out.reshape(out.size(0),-1).transpose(0,1)
        return out

class NTXentLoss(nn.Module):
    def __init__(self, temperature, config):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss()
        self.temperature = temperature
        self.config = config
        
    def forward(self, z_i, z_j):
        batch_size = z_i.size(0)
 
        z = torch.cat((z_i, z_j), dim=0)  # [2*B, C]

        # Select similarity metric based on configuration
        if self.config.similarity_metric == "cosine":
            # Cosine similarity
            z_norm = z / (z.norm(dim=-1, keepdim=True) + 1e-8)
            similarity_matrix = (z_norm @ z_norm.t()) / self.temperature
        else:
            raise ValueError(f"Unknown similarity metric: {self.config.similarity_metric}")
        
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
            print("Using CIFAR10 classes 0-9 (all classes)")
        else:
            raise ValueError(f"Unknown CIFAR10 class selection: {config.cifar_classes}")
        
        train_dataset = Subset(train_dataset, train_indices)
        
    elif config.dataset == "CIFAR100":
        train_dataset = datasets.CIFAR100(root="./data", train=True, transform=transform, download=True)
        print("Using CIFAR100 classes 0-99 (all classes)")

    elif config.dataset == "STL10":
        train_dataset = datasets.STL10(root="./data", split='unlabeled', transform=transform, download=True)
        print("Using STL10 unlabeled dataset")
        
    else:
        raise ValueError(f"Unknown dataset: {config.dataset}")
    
    return train_dataset

if __name__ == "__main__":
    main()

