import os
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader, Subset, TensorDataset
import numpy as np
import random
import time
import pennylane as qml
import Unitary

# Configuration class for evaluation settings
class EvalConfig:
    def __init__(self):
        # Model Configuration (must match training config)
        self.representation = "Z"
        self.qnn = False  # Whether QNN was used during training (must match training config)
        self.embedding = "Angle"
        self.model_path = os.environ["CKPT"]  # Path to trained encoder
        
        # Dataset Configuration
        self.dataset = "CIFAR10"  # Options: "CIFAR10", "STL10"
        self.cifar_classes = "0-4"  # Options: "0-4", "5-9" for CIFAR10
        
        # Data Configuration
        self.normalize_data = False  # Options: True, False (must match training config)
        
        # Model Architecture Configuration
        self.num_qubits = 8
        self.feature_dim = 8
        
        # Training Configuration
        self.train_data_size = 25000  # Options: 5000, 10000, 15000, 20000, 25000 for CIFAR10
        self.batch_size = 256
        self.num_epochs = 100
        self.learning_rate = 1e-3
        self.schedule = [60, 80]  # Learning rate schedule milestones
        
        # Evaluation Configuration
        self.eval_split = "test"  # Options: "test", "train_unlabel" for CIFAR10
        
    def get_representation_operators_count(self):
        """Return the number of measurement operators for each representation type"""
        if self.representation == "Z":
            return 8  # 8 qubits * 1 Pauli operator
        else:
            raise ValueError(f"Unknown representation type: {self.representation}")
    
    def get_num_classes(self):
        """Return the number of classes based on dataset and class selection"""
        if self.dataset == "CIFAR10":
            return 5  # Both 0-4 and 5-9 have 5 classes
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
        print(f"Using Z representation with {len(single_qubit_ops_Z)} operators")
        return single_qubit_ops_Z
    else:
        raise ValueError(f"Unknown representation type: {config.representation}")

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
    if config.dataset == "CIFAR10" and config.cifar_classes == "5-9":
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
    def __init__(self, config, circuit):
        super().__init__()
        # Load ResNet18 and remove the final classification layer
        resnet = models.resnet18(pretrained=False)
        self.features = nn.Sequential(*list(resnet.children())[:-1])  # Remove the final fc layer
        # ResNet18's final feature dimension is 512
        self.fc = nn.Linear(512, config.feature_dim, bias=True)
        
        # Add QNN layer if it was used during training
        if config.qnn:
            self.qrl = qml.qnn.TorchLayer(circuit, weight_shapes={"weights": 4*config.num_qubits})
        else:
            self.qrl = None
    
    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)  
        x = self.fc(x)
        x = torch.sigmoid(x)
        out = x * np.pi
        
        # Apply QNN if it was part of the encoder during training
        if self.qrl is not None:
            out = self.qrl(inputs=out.transpose(0,1))
            out = out.reshape(out.size(0),-1).transpose(0,1)
        
        return out

# Main evaluation function
def main():
    # Initialize configuration
    config = EvalConfig()
    
    # Print configuration
    print("="*50)
    print("LINEAR EVALUATION CONFIGURATION")
    print("="*50)
    print(f"Representation Type: {config.representation}")
    print(f"QNN Used: {config.qnn}")
    print(f"Embedding Type: {config.embedding}")
    print(f"Dataset: {config.dataset}")
    if config.dataset == "CIFAR10":
        print(f"CIFAR10 Classes: {config.cifar_classes}")
    print(f"Data Normalization: {config.normalize_data}")
    print(f"Model Path: {config.model_path}")
    print(f"Training Data Size: {config.train_data_size}")
    print(f"Evaluation Split: {config.eval_split}")
    print(f"Batch Size: {config.batch_size}")
    print(f"Number of Epochs: {config.num_epochs}")
    print(f"Learning Rate: {config.learning_rate}")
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
        else:
            raise ValueError(f"Unknown CIFAR10 class selection: {config.cifar_classes}")
        
        train_loader_dataset = Subset(train_dataset, train_indices[:config.train_data_size])
        remap_labels(train_loader_dataset, config)
        
        # Evaluation dataset
        if config.eval_split == "test":
            eval_dataset = datasets.CIFAR10(root="./data", train=False, transform=transform_pre, download=True)
            if config.cifar_classes == "0-4":
                eval_indices = [i for i, t in enumerate(eval_dataset.targets) if t in [0, 1, 2, 3, 4]]
            else:
                eval_indices = [i for i, t in enumerate(eval_dataset.targets) if t in [5, 6, 7, 8, 9]]
            eval_dataset = Subset(eval_dataset, eval_indices)
            print("Using CIFAR10 test set for evaluation")
        else:  # train_unlabel
            eval_dataset = Subset(train_dataset, train_indices[config.train_data_size:])
            print(f"Using CIFAR10 train_unlabel set for evaluation (remaining {len(eval_dataset)} samples)")
        remap_labels(eval_dataset, config)
            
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
    
    # Initialize encoder (matching training architecture)
    encoder = Encoder(config, circuit)
    
    # Load trained encoder weights
    encoder.load_state_dict(torch.load(config.model_path, map_location='cpu'))
    
    # Freeze encoder parameters for linear evaluation
    for param in encoder.parameters():
        param.requires_grad = False

    
    # Initialize downstream classifier
    num_classes = config.get_num_classes()
    representation_dim = config.get_representation_operators_count()
    downstream = Downstream(input_dim=representation_dim, output_dim=num_classes)
    
    criterion = nn.CrossEntropyLoss()
    
    class Args:
        def __init__(self, config):
            self.lr = config.learning_rate
            self.schedule = config.schedule
            self.epochs = config.num_epochs
    
    args = Args(config)
    optimizer = optim.Adam(downstream.parameters(), lr=args.lr, weight_decay=1e-6)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder.to(device)
    downstream.to(device)
    
    print(f"Training on {len(train_loader_dataset)} samples")
    print(f"Evaluating on {len(eval_dataset)} samples")
    print(f"Device: {device}")
    print(f"Representation dimension: {representation_dim}")
    print(f"Number of classes: {num_classes}")
    print("Starting linear evaluation...")
    
    # Start time tracking
    evaluation_start_time = time.time()
    
    # Training loop
    # Compute frozen representations once (encoder is frozen and inputs are not augmented);
    # the 100-epoch linear evaluation below is unchanged
    def extract(dataset):
        feats, labels = [], []
        with torch.no_grad():
            for img, label in DataLoader(dataset, shuffle=False, batch_size=config.batch_size):
                encoded = encoder(img.to(device))
                f = torch.stack(circuit(encoded.transpose(0, 1)), dim=1)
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
        epoch_start_time = time.time()
        adjust_learning_rate(optimizer, epoch, args)
        current_lr = optimizer.param_groups[0]['lr']
        
        encoder.eval()
        downstream.train()
        epoch_loss = 0
        
        for img, label in train_loader:
            img, label = img.to(device), label.to(device)
            # Extract features from frozen encoder
            encoded = encoder(img)
            # Train linear classifier on frozen features
            if config.qnn:
                out = downstream(encoded)
            else:
                circuit_outputs = encoded          
                out = downstream(circuit_outputs.float())
            loss = criterion(out, label)
            optimizer.zero_grad()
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
                encoded = encoder(img)
                # Evaluate linear classifier
                if config.qnn:
                    out = downstream(encoded)
                else:
                    circuit_outputs = encoded          
                    out = downstream(circuit_outputs.float())
                pred = out.argmax(dim=1)

                correct += (pred == label).sum().item()
                total += label.size(0)
                
                for lbl in range(num_classes):
                    mask = (label == lbl)
                    correct_by_label[lbl] += (pred[mask] == lbl).sum().item()
                    total_by_label[lbl] += mask.sum().item()
                    
        acc = 100 * correct / total
        epoch_elapsed_time = time.time() - epoch_start_time
        print(f"Evaluation accuracy: {acc:.2f}%")
        print("Per-label Accuracy:")
        for lbl in range(num_classes):
            acc_lbl = 100 * correct_by_label[lbl] / total_by_label[lbl] if total_by_label[lbl] else 0
            print(f"Label {lbl}: {acc_lbl:.2f}%")
        print(f"Epoch time: {epoch_elapsed_time:.2f}s")
            
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch + 1
        print(f"Best accuracy: {best_acc:.2f}%")
        print("="*1000)
    
    # Calculate and print total evaluation time
    total_evaluation_time = time.time() - evaluation_start_time
    hours = int(total_evaluation_time // 3600)
    minutes = int((total_evaluation_time % 3600) // 60)
    seconds = int(total_evaluation_time % 60)
    
    print("="*50)
    print("EVALUATION COMPLETED")
    print("="*50)
    print(f"Best epoch: {best_epoch}")
    print(f"Best accuracy: {best_acc:.2f}%")
    print(f"Total evaluation time: {hours}h {minutes}m {seconds}s ({total_evaluation_time:.2f} seconds)")
    print(f"Average time per epoch: {total_evaluation_time / num_epochs:.2f} seconds")

if __name__ == "__main__":
    main()

