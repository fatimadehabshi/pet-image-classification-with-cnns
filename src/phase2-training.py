import torch
import skimage as ski
import numpy as np
from torch.utils.data import Dataset
import os
import pandas as pd
from torchvision import transforms as T
from torch.utils.data import DataLoader
import torch.nn as nn
import time
import copy
import matplotlib.pyplot as plt
from torchvision.io import read_image
from sklearn.metrics import confusion_matrix
import seaborn as sns
import imageio
import cv2


class PetDataset(Dataset):
    def __init__(self, annotations_file, img_dir, transform=None, target_transform=None):
        self.img_annotations = pd.read_csv(annotations_file)
        self.img_dir = img_dir
        self.transform = transform
        self.target_transform = target_transform

    def __len__(self):
        return len(self.img_annotations)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_annotations.iloc[idx, 0])
        image = ski.io.imread(img_path) / 255
        image = image[:, :, :3]
        class_label = self.img_annotations.iloc[idx, 2] - 1
        if self.transform:
            image = self.transform(image)
        if self.target_transform:
            class_label = self.target_transform(class_label)
        return image, class_label


size = 256
resize = T.Resize(size)
totensor = T.ToTensor()
trans = T.Compose([totensor, resize])

train = PetDataset(
    'F:\\Uni\\Term 6\\ComputatinalIntelligence\\Project\\3\\phase2\\phase2\\annotations_aug\\annotations_train_B2.csv',
    'F:\\Uni\\Term 6\\ComputatinalIntelligence\\Project\\3\\phase2\\phase2\\img_augmented_processed\\', transform=trans)
valid = PetDataset(
    'F:\\Uni\\Term 6\\ComputatinalIntelligence\\Project\\3\\phase2\\phase2\\annotations_aug\\annotations_valid_B2.csv',
    'F:\\Uni\\Term 6\\ComputatinalIntelligence\\Project\\3\\phase2\\phase2\\img_augmented_processed\\', transform=trans)
test = PetDataset(
    'F:\\Uni\\Term 6\\ComputatinalIntelligence\\Project\\3\\phase2\\phase2\\annotations_aug\\annotations_test_B2.csv',
    'F:\\Uni\\Term 6\\ComputatinalIntelligence\\Project\\3\\phase2\\phase2\\img_augmented_processed\\', transform=trans)

train_loader = DataLoader(train, batch_size=64, shuffle=True)
valid_loader = DataLoader(valid, batch_size=len(valid), shuffle=True)
test_loader = DataLoader(test, batch_size=len(test), shuffle=True)

train_b2_img, train_b2_label = next(iter(train_loader))
print('shape of training batch (images): {}'.format(train_b2_img.shape))
print('shape of training batch (labels): {}'.format(train_b2_label.shape))
plt.imshow(train_b2_img[np.random.randint(64)].permute(1, 2, 0))  # plt.imshow needs the shape to be (x,y,3)
plt.show()


def model_dict(model, iteration, current_train_accuracy, current_valid_accuracy):
    """
    Returns a dictionary with a deep copy of the model in its current state and the associated accuracy metrics.
    """

    return {'current_model': copy.deepcopy(model), 'current_iter': copy.deepcopy(iteration),
            'current_train_acc': copy.deepcopy(current_train_accuracy),
            'current_valid_acc': copy.deepcopy(current_valid_accuracy)}


def add_to_saved_models(saved_models, length, model, iteration, current_train_accuracy, current_valid_accuracy):
    """
    saved_models is a list of specified length where we save the deep copies of the model at different training stages with the best validation accuracies.

    This function adds a dictionary created by model_dict(...) defined above either if the list of saved_models is not full yet, or if the current version of the model is better than the worst one already saved in the list.
    """

    dic = model_dict(model, iteration, current_train_accuracy, current_valid_accuracy)

    if len(saved_models) < length:
        saved_models.append(dic)
    else:
        valid_acc_list = [dictionary['current_valid_acc'] for dictionary in saved_models]
        min_valid_acc = min(valid_acc_list)
        min_valid_index = valid_acc_list.index(min_valid_acc)

        if dic['current_valid_acc'] > min_valid_acc:
            saved_models[min_valid_index] = dic


class PetCNN6(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3),
            nn.MaxPool2d(kernel_size=4, stride=2),
            nn.BatchNorm2d(8),
            nn.ReLU())

        self.conv2 = nn.Sequential(
            nn.Dropout2d(0.2),
            nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3),
            nn.MaxPool2d(kernel_size=4, stride=2),
            nn.BatchNorm2d(16),
            nn.ReLU())

        self.conv3 = nn.Sequential(
            nn.Dropout2d(0.3),
            nn.Conv2d(in_channels=16, out_channels=64, kernel_size=3),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU())

        self.conv4 = nn.Sequential(
            nn.Dropout2d(0.1),
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU())

        self.conv5 = nn.Sequential(
            nn.Dropout(0.1),
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.BatchNorm2d(256),
            nn.ReLU())

        self.conv6 = nn.Sequential(
            nn.Dropout(0.1),
            nn.Conv2d(in_channels=256, out_channels=370, kernel_size=3),
            nn.MaxPool2d(kernel_size=3, stride=1),
            nn.BatchNorm2d(370),
            nn.ReLU())

        self.conv7 = nn.Sequential(
            nn.Conv2d(in_channels=370, out_channels=512, kernel_size=3),
            nn.MaxPool2d(kernel_size=3, stride=1),
            nn.BatchNorm2d(512),
            nn.ReLU()
        )

        self.dense1 = nn.Sequential(nn.Dropout(0.2),
                                    nn.Linear(int(370 * ((size - 224) / 32) * ((size - 224) / 32)), 37))

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.conv3(out)
        out = self.conv4(out)
        out = self.conv5(out)
        out = self.conv6(out)
        out = out.view(out.size(0),
                       -1)  # reshaping the output shaped (N,C,H,W) from the conv layer to (N,n_inp) for the dense layer
        out = self.dense1(out)
        out = nn.functional.log_softmax(out,
                                        dim=1)  # we'll use the NLL loss, so we used the log softmax function as reqd by pytorch

        return out


model = PetCNN6()
loss_function = nn.NLLLoss()

saved_models = []

learning_rate = 0.001
wt_decay = 0.0003
lr_decay = 0.75

optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=wt_decay)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=lr_decay)

num_epochs = 10

iteration = 0
iteration_list = []
train_loss_iter = []
train_accuracy_iter = []
valid_loss_iter = []
valid_accuracy_iter = []

start = time.time()

for epoch in range(num_epochs):
    for images, labels in train_loader:
        model.train()
        out = model(images.float())
        loss = loss_function(out, labels)

        optimizer.zero_grad()
        loss.backward()

        optimizer.step()

        iteration += 1

        if iteration % 25 == 0:

            end = time.time()
            print('Epoch:{}'.format(epoch))
            print('Iteration:{}'.format(iteration))
            print('Time taken for the last 25 iterations: {}'.format(end - start))
            print('Current learning rate:{}'.format(optimizer.param_groups[0]['lr']))

            if epoch > 0:

                model.eval()
                with torch.no_grad():
                    train_part = DataLoader(train, batch_size=1024, shuffle=True)
                    images_c, labels_c = next(iter(train_part))
                    train_out = model(images_c.float())
                    current_train_loss = loss_function(train_out, labels_c)
                    current_train_accuracy = (torch.max(train_out, 1)[1] == labels_c).sum() / 1024
                    print('Current training loss:{}'.format(current_train_loss))
                    print('Current training accuracy:{}'.format(current_train_accuracy))

                    valid_entire = next(iter(valid_loader))
                    valid_out = model(valid_entire[0].float())
                    current_valid_loss = loss_function(valid_out, valid_entire[1])
                    current_valid_accuracy = (torch.max(valid_out, 1)[1] == valid_entire[1]).sum() / len(valid)
                    print('Current validation loss:{}'.format(current_valid_loss))
                    print('Current validation accuracy:{}'.format(current_valid_accuracy))

                    train_loss_iter.append(current_train_loss)
                    train_accuracy_iter.append(current_train_accuracy)
                    valid_loss_iter.append(current_valid_loss)
                    valid_accuracy_iter.append(current_valid_accuracy)
                    iteration_list.append(iteration)

                    if current_valid_accuracy > 0.53:
                        add_to_saved_models(saved_models, 5, model, iteration, current_train_accuracy,
                                            current_valid_accuracy)

            start = time.time()

    scheduler.step()

fig = plt.figure(figsize=(12, 6))

loss_graph = fig.add_subplot(1, 2, 1)
loss_graph.plot(iteration_list, train_loss_iter, 'r-')[0]  # the [0] to get the first element of the tuple returned
loss_graph.plot(iteration_list, valid_loss_iter, 'g-')[0]
loss_graph.set_xlabel('iteration')
loss_graph.set_ylabel('loss')
loss_graph.set_xlim(0, 10500)
loss_graph.set_ylim(0, 5)

acc_graph = fig.add_subplot(1, 2, 2)
acc_graph.plot(iteration_list, train_accuracy_iter, 'r-')[0]
acc_graph.plot(iteration_list, valid_accuracy_iter, 'g-')[0]
acc_graph.set_xlabel('iteration')
acc_graph.set_ylabel('accuracy')
acc_graph.set_xlim(0, 10500)
acc_graph.set_ylim(0, 1)

plt.show()

model.eval()

valid_e = next(iter(valid_loader))
valid_o = model(valid_e[0].float())
valid_loss = loss_function(valid_o,valid_e[1])
valid_accuracy = (torch.max(valid_o,1)[1]==valid_e[1]).sum()/len(valid)

print('validation loss:{}'.format(valid_loss))
print('validation accuracy:{}'.format(valid_accuracy))

model.eval()

test_entire = next(iter(test_loader))
test_out = model(test_entire[0].float())
test_loss = loss_function(test_out, test_entire[1])
test_accuracy = (torch.max(test_out, 1)[1] == test_entire[1]).sum() / len(test)

print('Test loss:{}'.format(test_loss))
print('Test accuracy:{}'.format(test_accuracy))
print()