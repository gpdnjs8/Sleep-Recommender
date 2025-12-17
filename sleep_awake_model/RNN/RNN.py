import os
import glob
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler  # Z-Score 정규화

from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, cohen_kappa_score
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"  # GPU 사용 가능 여부에 따라 device 정보 저장


##### 전처리 함수 #####
def preprocess(file_name):
    df = pd.read_csv(file_name)
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%y-%m-%d %H:%M:%S:%f', errors='coerce')
    df.set_index('Timestamp', inplace=True)  # Timestamp를 인덱스로 설정

    # 수치형 특성과 범주형 특성
    numeric_feature = ['Acc X', 'Acc Y', 'Acc Z', 'Acc Linear X', 'Acc Linear Y', 'Acc Linear Z',
                       'Gyro X', 'Gyro Y', 'Gyro Z', 'Proximity', 'Step', 'Light']
    categorical_feature = ['Screen', 'Sleep']

    # 수치형 특성과 범주형 특성으로 분리
    numeric_df = df[numeric_feature].copy()
    categorical_df = df[categorical_feature].copy()

    # 데이터 기준 간격(50ms)으로 리샘플링 : 결측치 채우기 위함
    numeric_df = numeric_df.resample(rule='50ms', origin='start').mean()
    categorical_df = categorical_df.resample(rule='50ms', origin='start').max()

    # 1초 간격으로 샘플링
    resample_numeric_df = numeric_df.resample(rule='1s', origin='start').mean()
    resample_categorical_df = categorical_df.resample(rule='1s', origin='start').max()

    # 결측치 보완
    resample_numeric_df.interpolate(method='linear', inplace=True)
    resample_categorical_df.ffill(inplace=True)

    # 타입 지정
    resample_numeric_df = resample_numeric_df.astype('Float32')
    resample_categorical_df = resample_categorical_df.astype('Float32')

    # 데이터 정규화 : Z-Score 방식 (수치형 데이터만)
    z_scaler = StandardScaler()
    z_scaler.fit(resample_numeric_df)  # fitting
    z_scaled_data = z_scaler.transform(resample_numeric_df)  # 데이터 변환
    z_scaled_data = pd.DataFrame(z_scaled_data, columns=numeric_feature,
                                 index=resample_numeric_df.index)  # dataframe으로 변환

    # 'Screen' 특성 추가
    z_scaled_data['Screen'] = resample_categorical_df['Screen'].values

    # X와 y로 분할
    X_all = z_scaled_data
    y_all = resample_categorical_df['Sleep']

    return X_all, y_all


#####################

##### 데이터셋 클래스 #####
class SleepDataset(Dataset):
    def __init__(self, data_dir, mode, window_size, stride):
        self.window_size = window_size
        self.stride = stride

        all_dirs = sorted(glob.glob(os.path.join(data_dir, mode, '*')))

        self.X = []
        self.y = []

        for dir in all_dirs:
            csv_files = sorted(glob.glob(os.path.join(dir, '*.csv')))  # 폴더에 있는 모든 csv 파일

            # 각 파일에 대해 전처리
            for file_name in csv_files:
                X_all, y_all = preprocess(file_name)

                for i in range(0, len(X_all) - window_size + 1, stride):
                    x_window = X_all.iloc[i:i + window_size].values
                    y_label = y_all.iloc[i + window_size - 1]  # 마지막 시점 라벨

                    self.X.append(x_window)
                    self.y.append(y_label)

        self.X = torch.tensor(self.X, dtype=torch.float32)
        self.y = torch.tensor(self.y, dtype=torch.float32)

    def __getitem__(self, index):
        x = self.X[index].clone().detach().float()
        y = self.y[index].clone().detach().float()
        return x, y

    def __len__(self):
        return len(self.X)


##################

##### RNN 클래스 #####
class SleepRNN(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.rnn = nn.RNN(input_size, self.hidden_size, self.num_layers, batch_first=True)  # RNN 레이어
        self.fc = nn.Linear(self.hidden_size, 1)

    def init_hidden(self, batch_size):
        hidden = torch.zeros(self.num_layers, batch_size, self.hidden_size)
        return hidden

    def forward(self, x):
        h = self.init_hidden(x.size(0)).to(x.device)  # 초기 hidden state
        out, h = self.rnn(x, h)  # RNN에 입력과 초기 상태를 넣음
        out = out[:, -1, :]  # 마지막 타임스텝의 출력
        final_output = self.fc(out)  # FC 레이어에 out 값 입력

        return final_output


######################

##### Training, Testing 함수 #####
def run_train(num_epochs, model, data_loader, criterion, optimizer, device):
    print('Start training..')
    model.train()

    for epoch in range(num_epochs):
        total_loss = 0.0  # 누적 loss 값 (에폭마다 초기화)

        for step, (sequence, target) in enumerate(data_loader):
            sequence = sequence.type(torch.float32)
            target = target.type(torch.float32).unsqueeze(1)
            sequence, target = sequence.to(device), target.to(device)

            outputs = model(sequence)  # forward
            loss = criterion(outputs, target)  # loss 계산

            optimizer.zero_grad()  # gradient 초기화
            loss.backward()  # backward
            optimizer.step()  # parameter 업데이트

            total_loss += loss.item()  # loss 값 누적

        avg_loss = total_loss / len(data_loader)
        print(f"Epoch [{epoch + 1}/{num_epochs}], Average Loss: {avg_loss:.4f}")


def run_test(model, data_loader, criterion, device):
    print('\nStart test..')
    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_preds = []
    all_targets = []

    with torch.no_grad():
        for step, (sequence, target) in enumerate(data_loader):
            sequence = sequence.type(torch.float32)
            target = target.type(torch.float32).unsqueeze(1)
            sequence, target = sequence.to(device), target.to(device)

            outputs = model(sequence)
            loss = criterion(outputs, target)

            probs = torch.sigmoid(outputs)
            preds = (probs >= 0.5).float()  # 예측 값

            batch_size = target.size(0)

            total_loss += loss.item() * batch_size
            total_samples += batch_size

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(target.cpu().numpy().astype(int))

    avg_loss = total_loss / total_samples  # 평균 Loss
    acc = accuracy_score(all_targets, all_preds)  # Accuracy
    f1 = f1_score(all_targets, all_preds)  # F1-Score
    kappa = cohen_kappa_score(all_targets, all_preds)  # Kappa
    cm = confusion_matrix(all_targets, all_preds)  # Confusion matrix

    print(f"Test Loss: {avg_loss:.4f}")
    print(f"Test Accuracy: {acc:.4f}")
    print(f"Test F1-Score: {f1:.4f}")
    print(f"Test Cohen's Kappa: {kappa:.4f}")
    print("Confusion Matrix:")
    print(cm)


#################################

#### 파라미터 #####
window_size = 30  # 윈도우 크기
stride = 30  # 윈도우 겹치는 크기
batch_size = 64  # 한 번에 모델이 학습 하는 샘플 개수

input_size = 13  # 입력으로 쓸 특성 개수
hidden_size = 64
num_layers = 2  # 레이어 몇 층으로 쌓을지
##################

##### 데이터 가져오기 #####
data_dir = '../data/'
train_data = SleepDataset(data_dir, 'train', window_size, stride)  # 훈련용 데이터
test_data = SleepDataset(data_dir, 'test', window_size, stride)  # 테스트용 데이터

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, drop_last=True)
test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False, drop_last=True)
########################

##### 모델 생성 #####
torch.manual_seed(7777)  # 일관된 weight initialization을 위한 random seed 설정
model = SleepRNN(input_size, hidden_size, num_layers)  # 모델 생성
model = model.to(device)
criterion = nn.BCEWithLogitsLoss()  # 손실 함수
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # Adam optimizer
####################ㅇ

##### 파라미터 #####
num_epochs = 5  # 훈련 횟수
###################

##### Training #####
run_train(num_epochs, model, train_loader, criterion, optimizer, device)
####################

##### Testing #####
run_test(model, test_loader, criterion, device)
###################