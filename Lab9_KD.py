import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import time

# ==========================================
# 1. DATASET SETUP (CIFAR-10)
# ==========================================
def get_dataloaders(batch_size=128):
    # Standard transforms for CIFAR-10
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    trainset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=batch_size, shuffle=True, num_workers=2)

    testset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size, shuffle=False, num_workers=2)

    return trainloader, testloader


# ==========================================
# 2. MODEL ARCHITECTURES
# ==========================================
class TeacherNet(nn.Module):
    """A larger, deeper Convolutional Network"""
    def __init__(self):
        super(TeacherNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(256 * 4 * 4, 512)
        self.fc2 = nn.Linear(512, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = self.pool(F.relu(self.conv3(x)))
        x = x.view(-1, 256 * 4 * 4)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class StudentNet(nn.Module):
    """A much smaller, shallower Convolutional Network"""
    def __init__(self):
        super(StudentNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 32 * 8 * 8)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


# ==========================================
# 3. KNOWLEDGE DISTILLATION LOSS (From Lab)
# ==========================================
def soft_target_loss(student_logits, teacher_logits, temperature):
    # 1. Scale both student and teacher logits by the temperature
    student_logits_scaled = student_logits / temperature
    teacher_logits_scaled = teacher_logits / temperature
    
    # 2. Apply log_softmax to student scaled logits
    # TODO: Implement this line
    student_log_probs = 
    
    # 3. Apply softmax to teacher scaled logits
    # TODO: Implement this line
    teacher_probs = 
    
    # 4. Calculate the KL Divergence (use reduction='batchmean')
    # TODO: Implement this line
    loss_kd = 

    return loss_kd

class DistillationLoss(nn.Module):
    def __init__(self, alpha=0.5, temperature=4.0):
        super(DistillationLoss, self).__init__()
        self.alpha = alpha
        self.temperature = temperature
        self.criterion_ce = nn.CrossEntropyLoss()

    def forward(self, student_logits, teacher_logits, true_labels):
        # 1. Calculate standard CE loss using hard labels
        # TODO: Implement this line
        loss_ce = 
        
        # 2. Calculate soft target loss using your function from Task 1
        loss_distillation = soft_target_loss(student_logits, teacher_logits, self.temperature)
        
        # 3. Combine losses using alpha and the T^2 scaling factor
        # TODO: Implement this line
        total_loss = 
        
        return total_loss


# ==========================================
# 4. TRAINING & EVALUATION FUNCTIONS
# ==========================================
def train_standard(model, train_loader, epochs, lr, device, model_name="Model"):
    """Standard training loop for the Teacher or Baseline Student."""
    print(f"\n--- Training {model_name} ---")
    model.to(device)
    # optimizer = optim.Adam(model.parameters(), lr=lr)
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs} - Loss: {running_loss/len(train_loader):.4f}")

def train_distillation(student, teacher, train_loader, epochs, lr, device, alpha, temperature):
    """Training loop for the Student using Knowledge Distillation."""
    print(f"\n--- Training Distilled Student (Alpha: {alpha}, T: {temperature}) ---")
    student.to(device)
    teacher.to(device)
    
    # optimizer = optim.Adam(student.parameters(), lr=lr)
    optimizer = optim.SGD(student.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    distill_criterion = DistillationLoss(alpha=alpha, temperature=temperature)
    
    student.train()
    teacher.eval() # Teacher is frozen
    
    for epoch in range(epochs):
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            
            # 1. Forward pass through the student model
            student_logits = student(inputs)
            
            # 2. Forward pass through the teacher model 
            with torch.no_grad():
                #  call the teacher model
                teacher_logits = 
            
            # 3. Calculate the total distillation loss using your DistillationLoss class
            # TODO: Implement this line distill_criterion(student_logits, teacher_logits, labels)
            loss = 

            # 4. Perform the backward pass and optimization step
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch {epoch+1}/{epochs} - Loss: {running_loss/len(train_loader):.4f}")

def evaluate(model, test_loader, device, model_name="Model"):
    """Evaluates the model on the test set."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100 * correct / total
    print(f"{model_name} Test Accuracy: {accuracy:.2f}%")
    return accuracy


# ==========================================
# 5. MAIN EXECUTION BLOCK
# ==========================================
if __name__ == "__main__":
    # Setup Device (Use GPU/MPS if available)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Hyperparameters
    EPOCHS_TEACHER = 40
    EPOCHS_STUDENT = 40
    LEARNING_RATE = 0.001
    BATCH_SIZE = 128
    
    # Get Data
    print("Loading CIFAR-10 data...")
    train_loader, test_loader = get_dataloaders(batch_size=BATCH_SIZE)
    
    # 1. Train the Teacher
    teacher = TeacherNet()
    train_standard(teacher, train_loader, epochs=EPOCHS_TEACHER, lr=LEARNING_RATE, device=device, model_name="Teacher")
    evaluate(teacher, test_loader, device, model_name="Teacher")
    
    # 2. Train the Baseline Student (No Distillation)
    baseline_student = StudentNet()
    train_standard(baseline_student, train_loader, epochs=EPOCHS_STUDENT, lr=LEARNING_RATE, device=device, model_name="Baseline Student")
    evaluate(baseline_student, test_loader, device, model_name="Baseline Student")
    
    # 3. Train the Distilled Student (With Knowledge Distillation)
    distilled_student = StudentNet()
    train_distillation(distilled_student, teacher, train_loader, epochs=EPOCHS_STUDENT, lr=LEARNING_RATE, device=device, alpha=0.2, temperature=4.0)
    evaluate(distilled_student, test_loader, device, model_name="Distilled Student")
    
    print("\n=== EXPERIMENT COMPLETE ===")
    print("Compare the Baseline Student Test Accuracy with the Distilled Student Test Accuracy!")