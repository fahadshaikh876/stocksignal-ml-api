import torch.nn as nn

class NewModel(nn.Module):
    def __init__(self,inputFeatures, hidden1, hidden2, output):
        super(NewModel, self).__init__()
        self.L1 = nn.Linear(inputFeatures,hidden1)
        self.relu = nn.ReLU()
        self.L2 = nn.Linear(hidden1, hidden2)
        self.L3 = nn.Linear(hidden2, output)

    def forward(self,x):
        out = self.L1(x)
        out = self.relu(out)
        out = self.L2(out)
        out = self.relu(out)
        out = self.L3(out)
        # out = torch.sigmoid(out)

        return out