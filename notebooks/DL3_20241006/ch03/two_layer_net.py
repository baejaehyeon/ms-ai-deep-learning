# coding: utf-8
import sys, os
import numpy as np

current_dir = os.path.dirname(__file__)
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from common.functions import *
from common.gradient import numerical_gradient

# 입력 → 숨김층 → 출력으로 이어지는 신경망(2개의 층)
# 실무에서는 개발할 땐 역전파 구현이 맞는지 수치미분으로 한 번 확인하고, 이후엔 역전파만 사용한다.
class TwoLayerNet:

    # 가중치 초기화
    # 모두 0이면 학습이 제대로 안 돼서 랜덤한 작은 값으로 시작
    def __init__(self, input_size, hidden_size, output_size, weight_init_std=0.01):
        self.params = {}

        # 입력층 -> 숨김층의 가중치와 편향
        self.params['W1'] = weight_init_std * np.random.randn(input_size, hidden_size)
        self.params['b1'] = np.zeros(hidden_size)

        # 숨김층 -> 출력층의 가중치와 편향
        self.params['W2'] = weight_init_std * np.random.randn(hidden_size, output_size)
        self.params['b2'] = np.zeros(output_size)

    # 예측
    def predict(self, x):
        W1, W2 = self.params['W1'], self.params['W2']
        b1, b2 = self.params['b1'], self.params['b2']

        a1 = np.dot(x, W1) + b1
        z1 = sigmoid(a1) # 0과 1사이 값으로 부드럽게 누름.
        a2 = np.dot(z1, W2) + b2
        y = softmax(a2) # 확률 분포로 계산

        return y

    # 손실을 구하는 함수(예측 결과 실패)
    # x : 입력 데이터, y : 예측 데이터, t : 정답 데이터
    def loss(self, x, t):
        y = self.predict(x)
        return cross_entropy_error(y, t)

    # 정확도를 구하는 함수(예측 결과 성공)
    # x : 입력 데이터, y : 예측 데이터, t : 정답 데이터
    def accuracy(self, x, t):
        y = self.predict(x)
        y = np.argmax(y, axis=1)
        t = np.argmax(t, axis=1)
        accuracy = np.sum(y == t) / float(x.shape[0])
        return accuracy

    # 기울기를 구하는 함수
    # 각 파라미터(가중치, 편향)를 아주 조금씩 변화시켜서 오차가 어떻게 변하는지 측정해 기울기를 구함
    def numerical_gradient(self, x, t):
        loss_W = lambda W: self.loss(x, t)

        grads = {}
        grads['W1'] = numerical_gradient(loss_W, self.params['W1'])
        grads['b1'] = numerical_gradient(loss_W, self.params['b1'])
        grads['W2'] = numerical_gradient(loss_W, self.params['W2'])
        grads['b2'] = numerical_gradient(loss_W, self.params['b2'])

        return grads
    
    # 역전파를 활용한 경사하강법
    # 위 numerical_gradient를 이용해 기울기를 구한 뒤, 하강시킴.
    def gradient(self, x, t):
        W1, W2 = self.params['W1'], self.params['W2']
        b1, b2 = self.params['b1'], self.params['b2']
        grads = {}

        batch_num = x.shape[0]

        # forward
        a1 = np.dot(x, W1) + b1
        z1 = sigmoid(a1)
        a2 = np.dot(z1, W2) + b2
        y = softmax(a2)

        # 오차가 어떻게 생겼는지 한 번에 계산해서(수학 공식을 이용해) 가중치마다 ‘바꿔야 할 방향과 크기’를 빠르게 계산함. 이 방법을 역전파라고 함.
        # 출력층 -> 숨김층 -> 입력층 순서대로 거슬러 올라가며 나눠줌.
        # 각 파라미터(가중치, 편향)가, 오차에 얼마나 영향을 주었는지 계산하고, 거슬러 올라가며 그 만큼 줄이도록 알려줄 신호를 생성함.
        # backward
        dy = (y - t) / batch_num
        grads['W2'] = np.dot(z1.T, dy)
        grads['b2'] = np.sum(dy, axis=0)

        da1 = np.dot(dy, W2.T)
        dz1 = sigmoid_grad(a1) * da1
        grads['W1'] = np.dot(x.T, dz1)
        grads['b1'] = np.sum(dz1, axis=0)

        return grads
    
