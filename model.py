import torch.nn as nn
import torch.nn.functional as F

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        
        # two 2D convolution layers, 1 -> 20, kernel size 5
        
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        
        # 2D dropout layer
        self.conv2_drop = nn.Dropout2d()
        
        # 2 fully connected (linear)
        self.fc1 = nn.Linear(320, 71)
        self.fc2 = nn.Linear(71, 10)
        
    def forward(self, x):
        # conv > pool > conv > pool > fc > fc 
        x = F.relu(F.max_pool2d(self.conv1(x), 2))
        x = F.relu(F.max_pool2d(self.conv2_drop(self.conv2(x)), 2))
        x = x.view(-1, 320)
        
        x = F.relu(self.fc1(x))
        x = F.dropout(x, training=self.training)
        x = self.fc2(x)
        
        return x # the loss function will deal with softmax