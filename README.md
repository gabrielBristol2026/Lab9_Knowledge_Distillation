
# Lab 9 - Response-Based Knowledge Distillation

## Introduction
In this lab, you will explore model compression through response-based knowledge distillation (KD). Large deep learning models (teachers) often achieve high accuracy but are too computationally expensive for deployment. You will implement the core components of KD to train a smaller, more efficient "student" network to mimic the soft probability distributions of a larger, pre-trained "teacher" network. This allows the student to achieve better performance than if it were trained on the dataset alone.

## Objectives
By the end of this lab, you will be able to:
* Understand the concept of "dark knowledge" and soft targets in neural network training.
* Implement a temperature-scaled softmax function to smooth probability distributions.
* Write a custom PyTorch loss function combining standard Cross-Entropy with Kullback-Leibler (KL) Divergence.
* Integrate a pre-trained teacher model's inference step into a student model's training loop.
* Evaluate the trade-offs between model size, inference speed, and accuracy on the CIFAR-10 dataset.

## Setup
Clone the lab repository from the command line:

```bash
git clone https://github.com/gabrielBristol2026/Lab9_Knowledge_Distillation.git
cd Lab9_Knowledge_Distillation
```

Activate your virtual environment:

```bash
source ~/AI_Society_env/bin/activate
```

Install the required Python packages:

```bash
pip install torch torchvision
```

## Part 1: Background & Base Code
In standard supervised training, a model is trained using a "hard" target (a one-hot vector) via standard Cross-Entropy Loss. In response-based distillation, the student model is trained to minimise the distance between its own output logits and the "soft" output logits of a pre-trained teacher model. 

To reveal the relationships between non-target classes (the "dark knowledge"), we apply a **temperature scaling** factor, $T$, to the softmax function:

$$p(z_i, T) = \frac{\exp(z_i/T)}{\sum_j \exp(z_j/T)}$$

You are provided one scripts. Read through it carefully before attempting the tasks:
* `Lab9_KD.py`: Contains the architectures for both the `TeacherNet` (a larger CNN) and the `StudentNet` (a smaller, lightweight CNN) and the main training script with empty blocks for the custom loss function.

## Part 2: Implementing the Distillation Components

### Task 1: Temperature-Scaled Softmax Loss (`soft_target_loss`)
Your first task is to implement the temperature-scaled loss function.

**What to do:**
Complete the `soft_target_loss` function. You will need to use PyTorch's `F.kl_div` to compute the difference between the teacher's soft targets and the student's soft predictions.

**Hint:**
PyTorch's `F.kl_div` expects the input (student) to be in log-space and the target (teacher) to be in standard probability space. Use `F.log_softmax(..., dim=1)` for the student and `F.softmax(..., dim=1)` for the teacher.

```python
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
```

### Task 2: The Total Distillation Loss
The overall loss function used to train the student is a linear combination of the standard task loss (Cross-Entropy with true labels) and the distillation loss. It is standard practice to multiply the distillation loss by $T^2$ to ensure the gradients remain balanced relative to the hard-target loss.

$$\mathcal{L}_{Total} = \alpha \mathcal{L}_{CE}(y, z_s) + (1 - \alpha) T^2 \mathcal{L}_{KD}(z_t, z_s)$$

**What to do:**
Complete the `DistillationLoss` class to combine the standard Cross-Entropy loss with the soft target loss you implemented in Task 1.

```python
class DistillationLoss(nn.Module):
    def __init__(self, alpha=0.1, temperature=3.0):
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
```

## Part 3: Integrating into the Training Loop

### Task 3: Modify the Training Loop
Now that you have your distillation loss function, integrate it into the training loop inside `train_distillation.py`.

**What to do:**
Fill in the missing lines in the training loop to compute the forward pass of both models and calculate the combined distillation loss.

**Hint:**
Remember that we *do not* want to train the teacher model. Put it in `.eval()` mode and use `torch.no_grad()` when passing data through the teacher to save memory and computation time.

```python
# Inside the training loop (train_distillation function):
for inputs, labels in train_loader:
    inputs, labels = inputs.to(device), labels.to(device)
    optimizer.zero_grad()
    
    # 1. Forward pass through the student model
    student_logits = student_model(inputs)
    
    # 2. Forward pass through the teacher model 
    # TODO: Implement this block (remember to prevent gradient calculation for the teacher)
        
    # 3. Calculate the total distillation loss using your DistillationLoss class
    # TODO: Implement this line
    loss = 
    
    # 4. Perform the backward pass and optimization step
    loss.backward()
    optimizer.step()
```

## Part 4: Analysis Questions
Once your code is running, train a Baseline Student (using standard Cross-Entropy only) and a Distilled Student (using your custom loss with $T=4.0$ and $\alpha=0.2$). 

1. **Accuracy Gap:** How did the final test accuracy of the distilled student compare to the baseline student? Record both values.
2. **Temperature:** Why do we apply temperature scaling to the softmax function instead of just using the raw probabilities output by the teacher?
3. **Hyperparameters:** What happens to the training dynamics if you set the parameter $\alpha$ to 0? What happens if you set it to 1?
4. **Efficiency:** If you used CodeCarbon (from Lab 8) to measure the emissions of deploying the pre-trained Teacher model vs. deploying the Distilled Student model, what differences would you expect to see during inference?

## Outputs
* The completed `Lab9_KD.py` script.
* A CSV or terminal output screenshot showing the final test accuracy for the Baseline Student vs. the Distilled Student.
* Short written answers to the analysis questions in Part 4.
```