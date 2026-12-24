import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2 
from PIL import Image

seed = torch.seed()
batchsize = 64

training_data = datasets.MNIST(
    root="data",
    train=True,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
)

test_data = datasets.MNIST(
    root="data",
    train=False,
    download=True,
    transform=v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
)

train_dataloader = DataLoader(training_data, batch_size=batchsize, shuffle=True)
test_dataloader = DataLoader(test_data, batch_size=batchsize, shuffle=True)

print(torch.__version__)
device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")


class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.h1 = nn.Linear(784,256)
        self.h2 = nn.Linear(256,128)
        self.out= nn.Linear(128,10)
    def forward(self, x):
        x = nn.Flatten()(x) #ruft callmethode von Flatten auf
        x = self.h1(x)
        x = nn.ReLU()(x)
        x = self.h2(x)
        x = nn.ReLU()(x)
        x = self.out(x)
        x = nn.LogSoftmax(dim=1)(x) #alle Werte in einer Dimension(Bild) addieren sich zu 1
        return x
n1 = Network()
n1.to(device)
loss_fn = nn.NLLLoss()
optimizer = optim.Adam(n1.parameters(), lr=0.0001)

def train(netw,epoche,path, train_dataloader=train_dataloader,test_dataloader=test_dataloader):
    max_loss = np.inf #am anfang ist egal welcher loss erlaubt | np.inf ist unendlich
    #max_loss = 0.06718518
    train_loss = []  #speichert den loss pro epoche
    test_loss = []
    for e in range(1,epoche+1):
        epoch_train_loss = 0
        epoch_test_loss = 0
        netw.train()
        for features, labels in train_dataloader:
            features, labels = features.to(device), labels.to(device)
            out = netw(features)
            loss = loss_fn(out, labels)
            loss.backward() #führt backwardspropagation durch, um die Steigung der loss function zu berechnen
            optimizer.step() #bewegt die Gewichte in die Richtung, die den loss minimiert
            optimizer.zero_grad()   #setzt die Steigung wieder auf 0
            epoch_train_loss += loss.item() 
        netw.eval()

        with torch.no_grad():
            for features, labels in test_dataloader:
                features, labels = features.to(device), labels.to(device)
                out = netw(features)
                loss = loss_fn(out, labels)
                epoch_test_loss += loss.item()
            netw.train()

        epoch_train_loss = epoch_train_loss/len(train_dataloader)
        epoch_test_loss = epoch_test_loss/len(test_dataloader)

        train_loss.append(epoch_train_loss)
        test_loss.append(epoch_test_loss)

        print(f"Epoch {e}/{epoche}: train_loss = {epoch_train_loss:.8f}\ttest_loss = {epoch_test_loss:.8f}")  #.8f gibt an, dass der Loss als float mit 8 Nachkommastellen ausgegeben wird

        # speichert das Modell nur, wenn der test_loss kleiner ist als der bisherige max_loss
        if epoch_test_loss < max_loss:
            print(f'test_loss decreased ({max_loss:.8f}) --> ({epoch_test_loss:.8f}). Saving')
            torch.save(netw.state_dict(), path) #.state_dict() speichert Gewichte und Biases des Modells in einem Dictionary und verweist auf die Neuronen/Verbindungen in denen sie gespeichert sind
            max_loss = epoch_test_loss 
        else:
            print(f'test_loss did not decrease ({max_loss:.8f} --> {epoch_test_loss:.8f}).')



def check_image(img_path:str):
    img = Image.open(img_path)
    transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
    tensor = transform(img).to(device)
    if tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)
    with torch.no_grad():
        n1.eval()
        output = torch.exp(n1(tensor))
        predicted_class = torch.max(output, dim=1).indices.item()  # gibt die Klasse mit der höchsten Wahrscheinlichkeit zurück
        print(f"Predicted class: {predicted_class}")
        return predicted_class